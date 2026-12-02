"""RSS watchdog: process-level hard memory backstop via daemon thread.

Why: MLX's set_memory_limit() is a SOFT limit — the OS may allow the process
     to exceed it through memory pressure / swap.  A separate RSS watchdog polls
     the kernel's view of resident memory (via psutil) and forcibly terminates
     the process when real RSS exceeds the configured cap, giving an absolute
     ceiling that cannot be bypassed by generation code.
What: MemoryGuard spawns a daemon background thread that polls
      psutil.Process().memory_info().rss every poll_interval seconds.  When
      RSS > limit_bytes the on_exceed callback fires.  The default callback
      prints a Rich error to stderr, kills any registered child subprocesses
      (see register_child/unregister_child), and calls os._exit(137) — a hard
      exit that cannot be caught by any try/except in user or generation code.
      start_rss_watchdog() is a convenience factory that constructs and starts
      a MemoryGuard in one call.

      register_child() / unregister_child() maintain a process-wide registry of
      live subprocess.Popen handles (e.g. the Wan mlx-video subprocess spawned
      by WanVideoGenerator).  os._exit(137) bypasses all finally/atexit
      handlers, so without this registry a Wan child alive when the watchdog
      fires would be orphaned.  _terminate_registered_children() is called
      from _default_on_exceed BEFORE os._exit and is also exposed standalone
      so tests can exercise the kill-all logic without triggering a real
      process exit.
Test: Inject a fake rss_getter returning a value above the limit and a fake
      on_exceed that sets a threading.Event; call start(); wait on the event
      (timeout 2 s); assert on_exceed was called.  Verify below-limit RSS
      does NOT fire on_exceed after 50 ms.  Verify start() is idempotent.
      See tests/test_memory_guard.py for register_child /
      _terminate_registered_children coverage.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from collections.abc import Callable
from typing import Any

import psutil
from rich.console import Console

_console: Console = Console(stderr=True)

#: Bytes per gigabyte — used in the default on_exceed message formatter.
_GB: int = 1024**3

# ---------------------------------------------------------------------------
# Child-subprocess registry
# ---------------------------------------------------------------------------
# Why: os._exit(137) in _default_on_exceed bypasses all Python-level
#      finally/atexit cleanup, so any live subprocess (e.g. the Wan mlx-video
#      child in generators/video.py) would be orphaned along with its own
#      Metal-JIT / multiprocessing resource_tracker grandchildren. Spawners
#      register their Popen handle here so the watchdog can best-effort kill
#      every live child's process group before the hard exit.
# What: A thread-safe set of live subprocess.Popen handles, guarded by
#      _children_lock. Generic over the registry so future subprocess-spawning
#      generators can reuse it without touching memory_guard internals.

_children_lock: threading.Lock = threading.Lock()
_children: set[subprocess.Popen[bytes]] = set()


def register_child(proc: subprocess.Popen[bytes]) -> None:
    """Register a live child subprocess for watchdog-triggered cleanup.

    Why: Lets the RSS watchdog find and kill subprocesses that are invisible
         to normal Python exception handling (os._exit bypasses finally).
    What: Adds proc to the module-level registry under _children_lock.
          Safe to call multiple times with the same proc (set semantics).
    Test: register_child(proc); assert proc is present in the registry
          (via _terminate_registered_children killing it).
    """
    with _children_lock:
        _children.add(proc)


def unregister_child(proc: subprocess.Popen[bytes]) -> None:
    """Remove a child subprocess from the watchdog registry.

    Why: Once a subprocess has been reaped by its own caller, the watchdog
         should not attempt to kill it again (the pid may have been reused
         by an unrelated process by the time the watchdog fires).
    What: Discards proc from the registry under _children_lock. A no-op if
          proc was never registered or already removed.
    Test: register_child(proc); unregister_child(proc); assert
          _terminate_registered_children() does not touch proc afterward.
    """
    with _children_lock:
        _children.discard(proc)


def _terminate_registered_children() -> None:
    """Best-effort SIGKILL every live registered child's process group.

    Why: Factored out of _default_on_exceed so tests can exercise the
         kill-all logic directly without calling os._exit (which would kill
         the test runner). Called unconditionally before the hard exit.
    What: Snapshots the registry, then for each child still alive
          (proc.poll() is None) sends SIGKILL to its process group via
          os.killpg(os.getpgid(pid), SIGKILL); falls back to proc.kill() when
          the process group cannot be reached (ProcessLookupError/OSError —
          e.g. the child already exited between the snapshot and the kill).
          A failure to kill one child never prevents attempting the rest.
    Test: Spawn a dummy long-running subprocess, register_child(proc); call
          this function directly; assert proc.poll() is not None afterward
          (process was killed). See tests/test_memory_guard.py.
    """
    with _children_lock:
        children = list(_children)

    for proc in children:
        if proc.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            try:
                proc.kill()
            except (ProcessLookupError, OSError):
                pass


def _default_on_exceed(rss_bytes: int, limit_bytes: int) -> None:
    """Log a fatal RSS-exceeded error to stderr and terminate the process.

    Why: The default action when RSS is exceeded must be unconditionally fatal —
         os._exit() bypasses all Python exception handlers and atexit callbacks
         so generation code cannot accidentally swallow the termination. Any
         live registered child subprocess (e.g. the Wan mlx-video subprocess)
         must be killed BEFORE the hard exit, since os._exit skips the
         finally block that would normally clean it up.
    What: Prints a rich error with current and limit GB values, best-effort
          kills all registered child subprocesses via
          _terminate_registered_children(), then calls os._exit(137).
          Exit code 137 = 128 + SIGKILL, the conventional code for an OOM
          termination.
    Test: Not called in unit tests — replace with a fake on_exceed that records
          the call and sets a threading.Event instead of exiting.
    """
    rss_gb = rss_bytes / _GB
    limit_gb = limit_bytes / _GB
    _console.print(
        f"[bold red]FATAL: RSS {rss_gb:.1f} GB exceeded cap {limit_gb:.1f} GB"
        " — aborting to protect the system[/bold red]"
    )
    _terminate_registered_children()
    os._exit(137)


class MemoryGuard:
    """Daemon thread that polls process RSS and calls on_exceed when over limit.

    Why: Provides a guaranteed hard memory ceiling that operates at the OS level
         (real resident set size) rather than the MLX layer, ensuring the process
         terminates before the system starts swapping regardless of what generation
         code does internally.
    What: Spawns a single daemon thread on start().  The thread calls rss_getter()
          every poll_interval seconds; when the return value exceeds limit_bytes
          it calls on_exceed(rss, limit) and exits.  Subsequent calls to start()
          while the thread is alive are silent no-ops (idempotent).
    Test: See module docstring for injection-based unit test patterns.
    """

    def __init__(
        self,
        limit_bytes: int,
        poll_interval: float = 0.5,
        on_exceed: Callable[[int, int], Any] | None = None,
        rss_getter: Callable[[], int] | None = None,
    ) -> None:
        """Initialise the guard without starting the background thread.

        Why: Separating construction from start() allows callers to configure
             the guard before activating it and makes injection of fake RSS
             getters / callbacks straightforward in tests.
        What: Stores all parameters; if rss_getter is None, builds a closure
              over a process object captured at construction time (avoids the
              overhead of constructing psutil.Process() on every poll).
        Test: Construct MemoryGuard(limit_bytes=1000); assert _thread is None.
              Pass rss_getter=lambda: 42; assert that callable is stored.
        """
        self._limit_bytes: int = limit_bytes
        self._poll_interval: float = poll_interval
        self._on_exceed: Callable[[int, int], Any] = (
            on_exceed if on_exceed is not None else _default_on_exceed
        )
        self._stop_event: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None

        # Capture psutil.Process at init time to avoid reconstructing on each
        # poll — creating psutil.Process() repeatedly has non-trivial overhead.
        if rss_getter is not None:
            self._rss_getter: Callable[[], int] = rss_getter
        else:
            _proc: psutil.Process = psutil.Process()

            def _default_rss() -> int:
                return int(_proc.memory_info().rss)

            self._rss_getter = _default_rss

    def start(self) -> None:
        """Start the RSS polling thread (idempotent — no-op if already running).

        Why: Idempotency is required because _ensure_mlx_configured may be
             called multiple times during a process lifetime (it short-circuits
             after the first run, but being safe about double-start here avoids
             subtle race conditions in test setups).
        What: Creates and starts a daemon thread named 'xgen-rss-watchdog'.
              Clears the stop event before starting so stop()+start() works.
              Second start() while thread is alive returns immediately.
        Test: Call start() twice; assert the same Thread object is stored
              (i.e. _thread identity is unchanged by the second call).
        """
        if self._thread is not None and self._thread.is_alive():
            return  # idempotent: don't spawn a second thread

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            daemon=True,
            name="xgen-rss-watchdog",
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the watchdog thread to exit on its next poll cycle.

        Why: Allows callers (especially tests) to cleanly shut the watchdog
             down without waiting for the next poll timeout.
        What: Sets the stop event; the poll loop checks this via
              threading.Event.wait() so it wakes up without sleeping through
              the full poll_interval.
        Test: Call start(); sleep briefly; call stop(); assert thread is no
              longer alive within a reasonable timeout.
        """
        self._stop_event.set()

    def _poll_loop(self) -> None:
        """Background thread body: poll RSS and fire on_exceed when over limit.

        Why: Running as a daemon thread means the watchdog does not prevent
             the process from exiting normally — it only acts when needed.
        What: Uses threading.Event.wait(timeout) as the sleep primitive so
              stop() can interrupt the wait immediately.  When RSS exceeds
              limit_bytes: calls on_exceed then returns (one-shot; avoids
              calling on_exceed repeatedly if the default callback is replaced
              by a test stub that doesn't exit the process).
        Test: Not directly tested; exercised via start() + rss_getter injection.
        """
        while not self._stop_event.wait(timeout=self._poll_interval):
            rss: int = self._rss_getter()
            if rss > self._limit_bytes:
                self._on_exceed(rss, self._limit_bytes)
                return  # one-shot: exit after first trigger


def start_rss_watchdog(
    limit_bytes: int,
    poll_interval: float = 0.5,
    on_exceed: Callable[[int, int], Any] | None = None,
) -> MemoryGuard:
    """Convenience factory: construct a MemoryGuard, start it, and return it.

    Why: Most callers just want to fire-and-forget a watchdog; this combines
         construction and start() into a single idiomatic call.
    What: Constructs MemoryGuard with the supplied parameters, calls start(),
          and returns the guard (so callers can stop() it if needed).
    Test: Call start_rss_watchdog(limit_bytes=10**18); assert returned guard
          has a live thread; call guard.stop().
    """
    guard = MemoryGuard(
        limit_bytes=limit_bytes,
        poll_interval=poll_interval,
        on_exceed=on_exceed,
    )
    guard.start()
    return guard
