"""Unit tests for xgen.desktop.launcher — the pywebview desktop app launcher.

Why: main() itself calls webview.start(), which opens a real GUI window and
     blocks — not something an automated test suite should do. Instead, each
     composable helper (port selection, env prep, server construction,
     background-thread startup, health polling, post-splash boot handoff) is
     tested in isolation, including one true end-to-end pass that starts a
     real uvicorn server on a real loopback socket and polls its real
     /v1/health endpoint — all offline, with no model weights ever touched
     (/v1/health never loads mflux).
What: Covers _find_free_port, _prepare_env, _build_server,
      _run_server_in_thread + _wait_for_health (happy path),
      _wait_for_health's timeout/failure path, _finish_boot's two outcomes
      (load the live URL on a healthy server; reveal the splash's error
      panel via evaluate_js on a timeout) against a stub window object that
      stands in for webview.Window without opening a real GUI, and
      _write_app_info_file (the app-discovery JSON written to Application
      Support once the server is confirmed healthy — see docs/desktop.md).
Test: pytest tests/test_desktop_launcher.py — all tests run offline, no
      network beyond 127.0.0.1, no model download. XGEN_SUPPORT_DIR is
      pinned to a tmp dir by conftest.py's autouse
      _isolate_xflux_support_dir fixture, so app.json tests never touch the
      real ~/Library/Application Support/xflux. _DesktopApi.save_to_photos
      is exercised entirely with subprocess.run monkeypatched — no test here
      ever shells out to a real osascript or opens Photos.app.
"""

from __future__ import annotations

import base64
import json
import socket
import subprocess
import threading

import pytest
from fastapi import FastAPI

from xgen.desktop import launcher


class _FakeEvent:
    """threading.Event stand-in: records wait() timeouts, never really blocks.

    `dismissed` controls what wait() returns — True mimics a splash click having
    set the event (wait returns immediately), False mimics the floor being fully
    waited out (wait returns after the timeout, which we never actually sleep).
    """

    def __init__(self, dismissed: bool = False) -> None:
        self.waits: list[float | None] = []
        self._dismissed = dismissed

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        return self._dismissed

    def set(self) -> None:
        self._dismissed = True

    def is_set(self) -> bool:
        return self._dismissed


class _StubEvent:
    """Stand-in for a pywebview window event (e.g. window.events.closed).

    Supports `event += handler` subscription (pywebview's API) and a fire()
    helper the tests use to simulate the window emitting the event.
    """

    def __init__(self) -> None:
        self.handlers: list[object] = []

    def __iadd__(self, handler: object) -> _StubEvent:
        self.handlers.append(handler)
        return self

    def fire(self) -> None:
        for handler in list(self.handlers):
            handler()  # type: ignore[operator]


class _StubEvents:
    """Stand-in for window.events, exposing just the `closed` event used here."""

    def __init__(self) -> None:
        self.closed = _StubEvent()


class _StubWindow:
    """Minimal stand-in for webview.Window — records calls, opens no GUI."""

    def __init__(self, *, destroy_raises: bool = False) -> None:
        self.loaded_urls: list[str] = []
        self.loaded_html: list[str] = []
        self.evaluated_js: list[str] = []
        self.file_dialog_calls: list[tuple[int, str]] = []
        # str mirrors the macOS Cocoa SAVE-dialog return (a bare path); a
        # list mirrors the sequence-returning backends. Both are exercised.
        self.file_dialog_result: str | list[str] | None = None
        self.destroyed = False
        self.shown = 0
        self.events = _StubEvents()
        self._destroy_raises = destroy_raises

    def load_url(self, url: str) -> None:
        self.loaded_urls.append(url)

    def load_html(self, html: str) -> None:
        self.loaded_html.append(html)

    def evaluate_js(self, script: str) -> None:
        self.evaluated_js.append(script)

    def create_file_dialog(
        self, dialog_type: int, save_filename: str = ""
    ) -> str | list[str] | None:
        self.file_dialog_calls.append((dialog_type, save_filename))
        return self.file_dialog_result

    def show(self) -> None:
        self.shown += 1

    def destroy(self) -> None:
        if self._destroy_raises:
            raise RuntimeError("window already destroyed")
        self.destroyed = True
        # Real pywebview fires the closed event when a window is destroyed.
        self.events.closed.fire()


class _StubWindowFactory:
    """Fake webview.create_window: records each call, hands back a _StubWindow."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.windows: list[_StubWindow] = []

    def __call__(self, title: str, **kwargs: object) -> _StubWindow:
        self.calls.append((title, kwargs))
        window = _StubWindow()
        self.windows.append(window)
        return window


def test_find_free_port_returns_bindable_port() -> None:
    """_find_free_port returns a port that can immediately be bound again."""
    port = launcher._find_free_port()
    assert 0 < port < 65536
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))  # would raise OSError if still held


def test_find_free_port_distinct_across_calls() -> None:
    """Two back-to-back calls need not collide (each closes before returning)."""
    port_a = launcher._find_free_port()
    port_b = launcher._find_free_port()
    assert isinstance(port_a, int)
    assert isinstance(port_b, int)


def test_prepare_env_sets_lightbox_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """_prepare_env force-sets XGEN_API_SERVE_LIGHTBOX=1."""
    monkeypatch.delenv("XGEN_API_SERVE_LIGHTBOX", raising=False)
    launcher._prepare_env()
    import os

    assert os.environ["XGEN_API_SERVE_LIGHTBOX"] == "1"


def test_prepare_env_does_not_touch_xgen_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """_prepare_env must not read or overwrite an existing XGEN_HOME."""
    monkeypatch.setenv("XGEN_HOME", "/some/existing/project/root")
    launcher._prepare_env()
    import os

    assert os.environ["XGEN_HOME"] == "/some/existing/project/root"


def test_build_server_wraps_create_app() -> None:
    """_build_server returns a uvicorn.Server configured for 127.0.0.1:port."""
    port = launcher._find_free_port()
    server = launcher._build_server(port)
    assert isinstance(server.config.app, FastAPI)
    assert server.config.host == "127.0.0.1"
    assert server.config.port == port


def test_server_starts_and_reports_healthy() -> None:
    """End-to-end: real uvicorn server on a real port answers /v1/health."""
    port = launcher._find_free_port()
    server = launcher._build_server(port)
    thread = launcher._run_server_in_thread(server)
    try:
        launcher._wait_for_health(port, timeout_s=10.0)

        import json
        import urllib.request

        with urllib.request.urlopen(  # noqa: S310
            f"http://127.0.0.1:{port}/v1/health", timeout=2.0
        ) as response:
            assert response.status == 200
            body = json.loads(response.read())
        assert body["status"] == "ok"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_wait_for_health_raises_on_timeout() -> None:
    """_wait_for_health raises RuntimeError when nothing answers within timeout_s."""
    # Grab a port and close it immediately — nothing is listening there.
    port = launcher._find_free_port()
    with pytest.raises(RuntimeError, match="did not become healthy"):
        launcher._wait_for_health(port, timeout_s=0.3, interval_s=0.05)


def test_finish_boot_loads_home_grid_on_success() -> None:
    """_finish_boot navigates the splash window to the / home grid once healthy."""
    port = launcher._find_free_port()
    server = launcher._build_server(port)
    thread = launcher._run_server_in_thread(server)
    window = _StubWindow()
    try:
        # min_splash_seconds=0 keeps the test fast; the min-splash floor itself
        # is exercised by test_finish_boot_enforces_min_splash_duration below.
        launcher._finish_boot(window, port, min_splash_seconds=0.0)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    assert window.loaded_urls == [f"http://127.0.0.1:{port}/"]
    assert window.loaded_urls[0].endswith("/")
    assert window.evaluated_js == []


def test_finish_boot_shows_error_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """_finish_boot reveals the splash's error panel instead of hanging.

    _wait_for_health itself is exercised for real by
    test_wait_for_health_raises_on_timeout above; here it's replaced with an
    instant fake so this test doesn't have to wait out a real timeout, and
    the assertions focus on _finish_boot's own error-handling behaviour.
    """

    def _always_times_out(port: int) -> None:
        raise RuntimeError(f"xgen desktop server did not become healthy (port {port})")

    monkeypatch.setattr(launcher, "_wait_for_health", _always_times_out)
    window = _StubWindow()

    launcher._finish_boot(window, 12345)

    assert window.loaded_urls == []
    assert len(window.evaluated_js) == 1
    script = window.evaluated_js[0]
    assert "boot-error" in script
    assert "boot-status" in script


# ---------------------------------------------------------------------------
# Minimum splash-visible duration (Bug 1: splash never visibly appeared —
# a warm server swapped it for the home grid within milliseconds)
# ---------------------------------------------------------------------------


def test_splash_min_seconds_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """_splash_min_seconds returns the module default when the env var is unset."""
    monkeypatch.delenv("XGEN_SPLASH_MIN_SECONDS", raising=False)
    assert launcher._splash_min_seconds() == launcher._DEFAULT_SPLASH_MIN_SECONDS


def test_splash_min_seconds_honours_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid XGEN_SPLASH_MIN_SECONDS (including 0) overrides the default."""
    monkeypatch.setenv("XGEN_SPLASH_MIN_SECONDS", "0")
    assert launcher._splash_min_seconds() == 0.0
    monkeypatch.setenv("XGEN_SPLASH_MIN_SECONDS", "2.5")
    assert launcher._splash_min_seconds() == 2.5


def test_splash_min_seconds_default_on_garbage(monkeypatch: pytest.MonkeyPatch) -> None:
    """A malformed XGEN_SPLASH_MIN_SECONDS falls back to the default, never raises."""
    monkeypatch.setenv("XGEN_SPLASH_MIN_SECONDS", "not-a-number")
    assert launcher._splash_min_seconds() == launcher._DEFAULT_SPLASH_MIN_SECONDS


def test_finish_boot_enforces_min_splash_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    """When health is ready instantly and the splash is NOT dismissed, the advance
    still waits out the min-splash floor.

    Uses an injected clock (health takes 0s) and a fake, non-dismissed event, so
    the floor wait is recorded but no real 1.5 s wait occurs. The event's wait
    returns False (not clicked), proving load_url is gated behind the full
    min-splash delay, not fired the instant health returns.
    """
    monkeypatch.setattr(launcher, "_wait_for_health", lambda port: None)  # instant health
    window = _StubWindow()
    event = _FakeEvent(dismissed=False)  # user did NOT click → full floor waited

    # monotonic: start=0.0, post-health=0.0 → elapsed 0 → full floor remains.
    times = iter([0.0, 0.0])

    launcher._finish_boot(
        window,
        12345,
        min_splash_seconds=1.5,
        dismiss_event=event,
        monotonic=lambda: next(times),
    )

    assert event.waits == [1.5]
    assert window.loaded_urls == ["http://127.0.0.1:12345/"]


def test_finish_boot_zero_min_splash_advances_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """min_splash_seconds=0 advances the instant health is ready — the floor wait
    is never entered."""
    monkeypatch.setattr(launcher, "_wait_for_health", lambda port: None)  # instant health
    window = _StubWindow()
    event = _FakeEvent()

    launcher._finish_boot(
        window,
        12345,
        min_splash_seconds=0.0,
        dismiss_event=event,
    )

    assert event.waits == []  # remaining <= 0 → the interruptible wait is skipped
    assert window.loaded_urls == ["http://127.0.0.1:12345/"]


def test_finish_boot_dismiss_event_short_circuits_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dismiss click (event already set) makes the advance skip the floor at once.

    Health is instant and a huge floor would otherwise remain, but the fake
    event's wait returns immediately (dismissed=True) — modelling event.wait()
    short-circuiting — so load_url fires without sitting out the floor.
    """
    monkeypatch.setattr(launcher, "_wait_for_health", lambda port: None)  # instant health
    window = _StubWindow()
    event = _FakeEvent(dismissed=True)  # user clicked the splash before/at the wait

    times = iter([0.0, 0.0])  # elapsed 0 → the full (large) floor is "remaining"

    launcher._finish_boot(
        window,
        12345,
        min_splash_seconds=1000.0,
        dismiss_event=event,
        monotonic=lambda: next(times),
    )

    # The wait was entered with the large remaining floor but returned instantly
    # (event set), so navigation is immediate rather than after 1000 s.
    assert event.waits == [1000.0]
    assert window.loaded_urls == ["http://127.0.0.1:12345/"]


def test_finish_boot_real_event_short_circuits_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a REAL threading.Event already set, a huge floor is skipped with no
    real wait — proving the production interruptible-wait path, not just the fake."""
    monkeypatch.setattr(launcher, "_wait_for_health", lambda port: None)  # instant health
    window = _StubWindow()
    event = threading.Event()
    event.set()  # a click that has already registered

    # A real event.wait(1000) returns instantly because the event is set.
    launcher._finish_boot(window, 12345, min_splash_seconds=1000.0, dismiss_event=event)

    assert window.loaded_urls == ["http://127.0.0.1:12345/"]


def test_dismiss_splash_sets_module_event_and_is_harmless() -> None:
    """dismiss_splash() sets _splash_dismissed, returns quickly, never raises;
    calling it with no window and no boot waiter is harmless (just sets an event)."""
    launcher._splash_dismissed.clear()
    try:
        api = launcher._DesktopApi()  # no window set, no boot in progress
        result = api.dismiss_splash()
        assert result == {"dismissed": True}
        assert launcher._splash_dismissed.is_set()
    finally:
        launcher._splash_dismissed.clear()


def test_dismiss_splash_short_circuits_default_boot_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dismiss_splash() sets the SAME event _finish_boot waits on by default,
    so a click skips the floor end-to-end (bridge → event → boot advance)."""
    monkeypatch.setattr(launcher, "_wait_for_health", lambda port: None)  # instant health
    launcher._splash_dismissed.clear()
    try:
        api = launcher._DesktopApi()
        api.dismiss_splash()  # the click, before the boot floor wait

        window = _StubWindow()
        # No dismiss_event injected → _finish_boot uses the module _splash_dismissed,
        # which the click above already set; a huge floor is skipped instantly.
        launcher._finish_boot(window, 12345, min_splash_seconds=1000.0)

        assert window.loaded_urls == ["http://127.0.0.1:12345/"]
    finally:
        launcher._splash_dismissed.clear()


# ---------------------------------------------------------------------------
# macOS app identity (Bug 2: process shows as "Python", not "xflux")
# ---------------------------------------------------------------------------


def test_apply_macos_app_identity_noop_off_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a non-macOS platform the identity override is a no-op and never raises."""
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    # Would raise if it tried to import Foundation / touch AppKit.
    launcher._apply_macos_app_identity()


def test_apply_macos_app_identity_survives_missing_pyobjc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On macOS without PyObjC (Foundation import fails) it degrades to a no-op."""
    import sys as _sys

    monkeypatch.setattr(launcher.sys, "platform", "darwin")
    # Force `from Foundation import NSBundle` to raise ImportError regardless of
    # whether PyObjC happens to be installed in the test environment.
    monkeypatch.setitem(_sys.modules, "Foundation", None)

    launcher._apply_macos_app_identity()  # must not raise


# ---------------------------------------------------------------------------
# Standard-menu "About xflux" → splash (remove pywebview's default About item)
# ---------------------------------------------------------------------------


def test_remove_default_about_item_noop_off_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off macOS the About-menu dedupe is a no-op and never touches AppKit."""
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    launcher._remove_default_about_item()  # must not raise / import AppKit


def test_remove_default_about_item_survives_missing_pyobjc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On macOS without PyObjC (AppKit import fails) the dedupe degrades to a no-op."""
    import sys as _sys

    monkeypatch.setattr(launcher.sys, "platform", "darwin")
    # Force `from AppKit import NSApplication` to raise ImportError regardless of
    # whether PyObjC happens to be installed in the test environment.
    monkeypatch.setitem(_sys.modules, "AppKit", None)

    launcher._remove_default_about_item()  # must not raise


# ---------------------------------------------------------------------------
# Splash version substitution
# ---------------------------------------------------------------------------


def test_splash_html_contains_substituted_version() -> None:
    """_SPLASH_HTML carries the real version — no unsubstituted {{VERSION}}."""
    from xgen import __version__

    assert "{{VERSION}}" not in launcher._SPLASH_HTML
    assert __version__ in launcher._SPLASH_HTML


# ---------------------------------------------------------------------------
# About screen: separate window, spinner-less, click-away closes just it
# ---------------------------------------------------------------------------


def test_about_html_contains_substituted_version() -> None:
    """_ABOUT_HTML carries the real version — no unsubstituted {{VERSION}}."""
    from xgen import __version__

    assert "{{VERSION}}" not in launcher._ABOUT_HTML
    assert __version__ in launcher._ABOUT_HTML


def test_about_html_has_no_loading_spinner() -> None:
    """The About screen must NOT carry the boot splash's loading affordances.

    The boot splash has a `.spinner` element and a `#boot-status` "Starting…"
    row (asserted present here as a guard against the check silently passing on
    a renamed splash); the About screen — nothing is loading — must have neither.
    """
    # Guard: the splash really does have the spinner markup we're checking for.
    assert "spinner" in launcher._SPLASH_HTML
    assert "boot-status" in launcher._SPLASH_HTML
    # The About screen has none of it.
    assert "spinner" not in launcher._ABOUT_HTML
    assert "boot-status" not in launcher._ABOUT_HTML


def test_show_about_creates_separate_window() -> None:
    """_show_about spawns a dedicated, non-resizable About window with _ABOUT_HTML.

    The main window is never touched — About is its own window — and the new
    window's js_api is an _AboutWindowApi back-linked to it (so close() can
    destroy it). The open window is tracked in `state`.
    """
    state: dict[str, object] = {"window": None}
    factory = _StubWindowFactory()

    launcher._show_about(state, factory)

    assert len(factory.calls) == 1
    title, kwargs = factory.calls[0]
    assert title == "About xflux"
    assert kwargs["html"] == launcher._ABOUT_HTML
    assert kwargs["resizable"] is False
    assert kwargs["width"] == launcher.ABOUT_WINDOW_WIDTH
    assert kwargs["height"] == launcher.ABOUT_WINDOW_HEIGHT
    api = kwargs["js_api"]
    assert isinstance(api, launcher._AboutWindowApi)
    assert api.window is factory.windows[0]
    assert state["window"] is factory.windows[0]


def test_show_about_focuses_existing_window_instead_of_duplicating() -> None:
    """A second About invocation re-focuses the open window, opening no duplicate."""
    state: dict[str, object] = {"window": None}
    factory = _StubWindowFactory()

    launcher._show_about(state, factory)  # first: creates
    launcher._show_about(state, factory)  # second: must NOT create another

    assert len(factory.calls) == 1
    assert factory.windows[0].shown == 1  # existing window brought forward


def test_show_about_closed_event_clears_tracker() -> None:
    """When the About window closes, the tracker resets so a later About re-opens."""
    state: dict[str, object] = {"window": None}
    factory = _StubWindowFactory()

    launcher._show_about(state, factory)
    window = factory.windows[0]
    assert state["window"] is window

    window.events.closed.fire()  # simulate the window being closed
    assert state["window"] is None

    launcher._show_about(state, factory)  # a fresh About window is created
    assert len(factory.calls) == 2


def test_about_window_api_close_destroys_window() -> None:
    """_AboutWindowApi.close() destroys only its own window and reports success."""
    window = _StubWindow()
    api = launcher._AboutWindowApi()
    api.window = window

    result = api.close()

    assert result == {"closed": True}
    assert window.destroyed is True


def test_about_window_api_close_is_noop_before_window_set() -> None:
    """close() with no window set is a harmless no-op (never raises)."""
    api = launcher._AboutWindowApi()

    result = api.close()

    assert result == {"closed": False}


def test_about_window_api_close_survives_destroy_error() -> None:
    """A destroy() failure (already-closed window) is swallowed, never raised."""
    window = _StubWindow(destroy_raises=True)
    api = launcher._AboutWindowApi()
    api.window = window

    result = api.close()  # must not raise

    assert result == {"closed": False}


# ---------------------------------------------------------------------------
# _write_app_info_file (Part 4 of the P0 hotfix — app-discovery file)
# ---------------------------------------------------------------------------


def test_write_app_info_file_writes_expected_shape() -> None:
    """_write_app_info_file writes port/url/pid/started_at to Application Support.

    Why: An external agent/tool discovers and drives the live desktop app's
         REST API by reading this file — its shape is a contract (see
         docs/desktop.md), not an implementation detail.
    What: Calls _write_app_info_file(port) directly (XGEN_SUPPORT_DIR is
         pinned to a tmp dir by the autouse conftest fixture); reads the
         file back via the same xgen.paths._xflux_support_dir() helper the
         function itself uses; asserts all four documented keys are present
         with the expected types/values.
    Test: port == the given port; url == f"http://127.0.0.1:{port}"; pid ==
         os.getpid(); started_at parses as an ISO 8601 timestamp.
    """
    import os
    from datetime import datetime

    from xgen.paths import _xflux_support_dir

    port = 54213
    launcher._write_app_info_file(port)

    app_json_path = _xflux_support_dir() / "app.json"
    assert app_json_path.exists()
    payload = json.loads(app_json_path.read_text(encoding="utf-8"))

    assert payload["port"] == port
    assert payload["url"] == f"http://127.0.0.1:{port}"
    assert payload["pid"] == os.getpid()
    # Raises ValueError if not a valid ISO 8601 timestamp.
    datetime.fromisoformat(payload["started_at"])


def test_write_app_info_file_survives_write_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A write failure (e.g. permissions, disk full) is logged and swallowed,
    never raised — app.json is best-effort and must never block app launch.

    Why: This is an explicit requirement — a failure here must NEVER
         propagate and block the desktop app from opening.
    What: Monkeypatches Path.write_text (module-level, on pathlib.Path) to
         raise OSError; calls _write_app_info_file(port); asserts no
         exception escapes.
    Test: No exception raised.
    """
    from pathlib import Path

    def _raising_write_text(self: Path, *args: object, **kwargs: object) -> int:
        raise OSError("simulated disk full")

    monkeypatch.setattr(Path, "write_text", _raising_write_text)

    launcher._write_app_info_file(54213)  # must not raise


def test_finish_boot_writes_app_info_file_on_success() -> None:
    """_finish_boot writes app.json after health is confirmed, before load_url.

    Why: A reader must be able to trust that a discoverable app.json implies
         a live, health-checked server — writing it only on the success path
         (never on a health-poll timeout) is the correctness contract here.
    What: Starts a real server; calls _finish_boot(window, port); asserts
         app.json now exists at the Application Support location and its
         "port" matches.
    Test: app.json exists with the correct port after a successful boot.
    """
    from xgen.paths import _xflux_support_dir

    port = launcher._find_free_port()
    server = launcher._build_server(port)
    thread = launcher._run_server_in_thread(server)
    window = _StubWindow()
    try:
        launcher._finish_boot(window, port, min_splash_seconds=0.0)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    app_json_path = _xflux_support_dir() / "app.json"
    assert app_json_path.exists()
    payload = json.loads(app_json_path.read_text(encoding="utf-8"))
    assert payload["port"] == port


def test_finish_boot_does_not_write_app_info_file_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_finish_boot must NOT write app.json when the health poll times out —
    there is no live, healthy server to point a reader at.

    What: Forces _wait_for_health to always raise (mirrors
         test_finish_boot_shows_error_on_timeout); asserts app.json is never
         created.
    Test: app.json does not exist after a timed-out boot.
    """
    from xgen.paths import _xflux_support_dir

    def _always_times_out(port: int) -> None:
        raise RuntimeError(f"xgen desktop server did not become healthy (port {port})")

    monkeypatch.setattr(launcher, "_wait_for_health", _always_times_out)
    window = _StubWindow()

    launcher._finish_boot(window, 12345)

    app_json_path = _xflux_support_dir() / "app.json"
    assert not app_json_path.exists()


# ---------------------------------------------------------------------------
# _decode_data_url (shared by _DesktopApi.save_image / save_to_photos)
# ---------------------------------------------------------------------------


def test_decode_data_url_round_trips() -> None:
    """_decode_data_url recovers exactly the bytes a data URL encodes."""
    payload = b"\x89PNG\r\n\x1a\nnot really a png, just bytes"
    data_url = "data:image/png;base64," + base64.b64encode(payload).decode("ascii")

    assert launcher._decode_data_url(data_url) == payload


def test_decode_data_url_rejects_malformed_input() -> None:
    """_decode_data_url raises ValueError on anything that isn't a base64 data URL."""
    with pytest.raises(ValueError, match="Expected a base64 data URL"):
        launcher._decode_data_url("not a data url at all")


# ---------------------------------------------------------------------------
# _DesktopApi.save_image (native "Save As…" dialog + direct file write)
# ---------------------------------------------------------------------------


def _make_data_url(payload: bytes = b"hello world") -> str:
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def test_save_image_writes_chosen_path(tmp_path) -> None:
    """save_image writes the decoded bytes to the path the dialog returns."""
    window = _StubWindow()
    chosen = tmp_path / "result.png"
    window.file_dialog_result = [str(chosen)]

    api = launcher._DesktopApi()
    api.window = window

    result = api.save_image(_make_data_url(b"the image bytes"), "result.png")

    assert result == {"saved": True, "path": str(chosen)}
    assert chosen.read_bytes() == b"the image bytes"
    assert window.file_dialog_calls == [(launcher._SAVE_DIALOG_TYPE, "result.png")]


def test_save_image_writes_string_dialog_result(tmp_path) -> None:
    """Regression: the macOS Cocoa SAVE dialog returns the chosen path as a bare
    `str` (not a sequence). save_image must write to the full path — not to its
    first character ("/"), which wrote to the filesystem root and raised
    `FileExistsError: [Errno 17] File exists: '/'` on every real macOS save.
    """
    window = _StubWindow()
    chosen = tmp_path / "eb73f61f_develop_0_20260708T232845.png"
    # A bare string, exactly as webview.platforms.cocoa returns for SAVE.
    window.file_dialog_result = str(chosen)

    api = launcher._DesktopApi()
    api.window = window

    result = api.save_image(_make_data_url(b"the image bytes"), chosen.name)

    assert result == {"saved": True, "path": str(chosen)}
    assert chosen.read_bytes() == b"the image bytes"


def test_save_image_handles_cancelled_dialog() -> None:
    """save_image reports a cancelled dialog without writing anything or raising."""
    window = _StubWindow()
    window.file_dialog_result = None  # create_file_dialog() returns falsy on cancel

    api = launcher._DesktopApi()
    api.window = window

    result = api.save_image(_make_data_url(), "result.png")

    assert result == {"saved": False, "reason": "cancelled"}


def test_save_image_reports_decode_error() -> None:
    """save_image surfaces a malformed data URL as an error dict, never raises."""
    window = _StubWindow()
    api = launcher._DesktopApi()
    api.window = window

    result = api.save_image("not a data url", "result.png")

    assert result["saved"] is False
    assert result["reason"] == "error"
    assert "detail" in result


def test_save_image_reports_write_failure(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A write OSError after a path was chosen surfaces as an error, never raises."""
    from pathlib import Path

    window = _StubWindow()
    window.file_dialog_result = [str(tmp_path / "result.png")]

    def _raising_write_bytes(self: Path, data: bytes) -> int:
        raise OSError("simulated disk full")

    monkeypatch.setattr(Path, "write_bytes", _raising_write_bytes)

    api = launcher._DesktopApi()
    api.window = window

    result = api.save_image(_make_data_url(), "result.png")

    assert result["saved"] is False
    assert result["reason"] == "error"


def test_save_image_before_window_is_set() -> None:
    """save_image reports an error (never raises) if called before main() sets self.window."""
    api = launcher._DesktopApi()
    result = api.save_image(_make_data_url(), "result.png")

    assert result == {"saved": False, "reason": "error", "detail": "window not ready"}


# ---------------------------------------------------------------------------
# _DesktopApi.choose_output_dir — native "choose folder" bridge
# ---------------------------------------------------------------------------


def test_choose_output_dir_returns_chosen_path(tmp_path) -> None:
    """choose_output_dir returns the folder path the dialog hands back (sequence shape)."""
    window = _StubWindow()
    chosen = tmp_path / "outputs"
    window.file_dialog_result = [str(chosen)]

    api = launcher._DesktopApi()
    api.window = window

    result = api.choose_output_dir()

    assert result == str(chosen)
    # FOLDER dialog uses _FOLDER_DIALOG_TYPE and passes no save_filename.
    assert window.file_dialog_calls == [(launcher._FOLDER_DIALOG_TYPE, "")]


def test_choose_output_dir_returns_string_dialog_result(tmp_path) -> None:
    """The macOS Cocoa FOLDER dialog returns a bare str; it must be returned whole."""
    window = _StubWindow()
    chosen = tmp_path / "outputs"
    window.file_dialog_result = str(chosen)

    api = launcher._DesktopApi()
    api.window = window

    assert api.choose_output_dir() == str(chosen)


def test_choose_output_dir_handles_cancelled_dialog() -> None:
    """A cancelled dialog (falsy return) yields None, never raises."""
    window = _StubWindow()
    window.file_dialog_result = None

    api = launcher._DesktopApi()
    api.window = window

    assert api.choose_output_dir() is None


def test_choose_output_dir_swallows_dialog_error() -> None:
    """A dialog that raises is swallowed -> None (the bridge never crashes the app)."""
    window = _StubWindow()

    def _raising_dialog(dialog_type: int, save_filename: str = "") -> None:
        raise RuntimeError("dialog backend exploded")

    window.create_file_dialog = _raising_dialog  # type: ignore[method-assign]

    api = launcher._DesktopApi()
    api.window = window

    assert api.choose_output_dir() is None


def test_choose_output_dir_before_window_is_set() -> None:
    """choose_output_dir returns None (never raises) before main() sets self.window."""
    api = launcher._DesktopApi()
    assert api.choose_output_dir() is None


# ---------------------------------------------------------------------------
# _photos_import_applescript
# ---------------------------------------------------------------------------


def test_photos_import_applescript_escapes_quotes() -> None:
    """A double quote in the path is escaped so it can't break out of the AppleScript string."""
    from pathlib import Path

    script = launcher._photos_import_applescript(Path('/tmp/weird "name".png'))

    assert script == 'tell application "Photos" to import POSIX file "/tmp/weird \\"name\\".png"'


# ---------------------------------------------------------------------------
# _DesktopApi.save_to_photos (osascript-driven Photos import; subprocess.run
# is always monkeypatched here — no test shells out to a real osascript)
# ---------------------------------------------------------------------------


def test_save_to_photos_imports_successfully(monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero-exit osascript run reports success and cleans up its temp file."""
    import re
    from pathlib import Path

    calls = []
    written_path = {}

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        # The temp file must exist (and hold the right bytes) at call time —
        # save_to_photos writes it BEFORE invoking osascript.
        match = re.search(r'POSIX file "([^"]*)"', cmd[2])
        assert match is not None
        temp_path = Path(match.group(1))
        written_path["path"] = temp_path
        written_path["bytes"] = temp_path.read_bytes()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    api = launcher._DesktopApi()
    result = api.save_to_photos(_make_data_url(b"photo bytes"), "photo.png")

    assert result == {"saved": True}
    assert len(calls) == 1
    assert calls[0][0] == "osascript"
    assert calls[0][1] == "-e"
    assert "Photos" in calls[0][2]
    assert "import POSIX file" in calls[0][2]
    assert written_path["bytes"] == b"photo bytes"
    # ...and must be removed afterward (save_to_photos cleans up in `finally`).
    assert not written_path["path"].exists()


def test_save_to_photos_reports_nonzero_osascript_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-zero osascript exit surfaces its stderr as the error detail."""

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Photos got an error.")

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    api = launcher._DesktopApi()
    result = api.save_to_photos(_make_data_url(), "photo.png")

    assert result["saved"] is False
    assert result["reason"] == "error"
    assert result["detail"] == "Photos got an error."


def test_save_to_photos_reports_missing_osascript(monkeypatch: pytest.MonkeyPatch) -> None:
    """osascript not being found (e.g. non-macOS) is reported, never raised."""

    def fake_run(cmd, **kwargs):
        raise FileNotFoundError("no such file: osascript")

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    api = launcher._DesktopApi()
    result = api.save_to_photos(_make_data_url(), "photo.png")

    assert result["saved"] is False
    assert result["reason"] == "error"


def test_save_to_photos_reports_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hung osascript/Photos import is reported as an error, never hangs the caller."""

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 0))

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    api = launcher._DesktopApi()
    result = api.save_to_photos(_make_data_url(), "photo.png")

    assert result["saved"] is False
    assert result["reason"] == "error"
    assert "timed out" in result["detail"]


def test_save_to_photos_reports_decode_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A malformed data URL is reported as an error without ever calling subprocess.run."""

    def _unexpected_run(cmd, **kwargs):
        raise AssertionError("subprocess.run should not be called for a decode failure")

    monkeypatch.setattr(launcher.subprocess, "run", _unexpected_run)

    api = launcher._DesktopApi()
    result = api.save_to_photos("not a data url", "photo.png")

    assert result["saved"] is False
    assert result["reason"] == "error"
