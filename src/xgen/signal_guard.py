"""SIGTERM-as-KeyboardInterrupt guard for long-running render commands.

Why: Wan subprocess cleanup (see generators/video.py) relies on a Python-level
     finally block to guarantee process-group teardown. That teardown only
     runs if the interrupting signal actually unwinds the Python call stack
     via an exception. SIGINT (Ctrl-C) already does this by default — Python's
     default SIGINT handler raises KeyboardInterrupt. SIGTERM does NOT —
     Python's default SIGTERM handler terminates the process immediately,
     skipping every finally block. This module installs a scoped SIGTERM
     handler that instead raises KeyboardInterrupt, so `xflux video --backend
     wan` and `xflux project render` tear down their Wan child cleanly whether
     stopped via Ctrl-C or `kill <pid>` (SIGTERM — e.g. from a process
     supervisor or `pkill`).
What: sigterm_as_keyboard_interrupt() is a contextmanager that installs a
      SIGTERM handler for its duration and unconditionally restores whatever
      handler was previously installed on exit (including on exception).
      Deliberately leaves SIGINT untouched (already raises KeyboardInterrupt)
      and is scoped per-command via the `with` block, so `xflux serve`
      (uvicorn, which installs its own SIGTERM handler) is unaffected as long
      as it never enters this context manager.
Test: Install the handler, os.kill(os.getpid(), signal.SIGTERM) inside the
      `with` block, assert KeyboardInterrupt is raised. Assert the previous
      handler is restored after the `with` block exits (including after an
      exception). See tests/test_signal_guard.py.
"""

from __future__ import annotations

import signal
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType


def _raise_keyboard_interrupt(signum: int, frame: FrameType | None) -> None:
    """Signal handler that converts a received SIGTERM into KeyboardInterrupt.

    Why: Reuses the exact exception type Ctrl-C already raises (KeyboardInterrupt)
         so a single except/finally code path in callers handles both signals.
    What: Raises KeyboardInterrupt unconditionally; signum/frame are unused
          (required by the signal.signal handler signature).
    Test: Call directly with arbitrary (signum, frame); assert KeyboardInterrupt
          is raised.
    """
    raise KeyboardInterrupt("received SIGTERM")


@contextmanager
def sigterm_as_keyboard_interrupt() -> Iterator[None]:
    """Install a scoped SIGTERM handler that raises KeyboardInterrupt.

    Why: Long-running render commands (Wan video subprocess, project render)
         need their finally-based cleanup to run when stopped by SIGTERM (a
         process supervisor or `kill`), not just on Ctrl-C (SIGINT).
    What: Saves the current SIGTERM handler, installs _raise_keyboard_interrupt,
          yields, then restores the previous handler in a finally block (runs
          even if the body raised). signal.signal() only works on the main
          thread — render commands are always invoked from the CLI main
          thread, so this is safe.
    Test: os.kill(os.getpid(), SIGTERM) inside the context raises
          KeyboardInterrupt; the previous handler is restored afterward
          (verified via signal.getsignal(signal.SIGTERM)). See
          tests/test_signal_guard.py.
    """
    previous_handler = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
