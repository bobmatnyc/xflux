"""Offline tests for the scoped SIGTERM→KeyboardInterrupt guard.

All tests are OFFLINE and send real signals to the current test process (no
subprocess, no network). Each test restores signal state before returning
(the context manager itself is responsible for this — the tests verify it).

Coverage:
  S1. SIGTERM raised inside the context is converted to KeyboardInterrupt.
  S2. The previous SIGTERM handler is restored on normal exit.
  S3. The previous SIGTERM handler is restored even when the body raises.
  S4. A previously-installed CUSTOM handler (not just the default) is restored,
      proving the guard saves/restores rather than resetting to SIG_DFL.
"""

from __future__ import annotations

import os
import signal
from types import FrameType

import pytest

from xgen.signal_guard import sigterm_as_keyboard_interrupt


class TestSigtermRaisesKeyboardInterrupt:
    """Sending SIGTERM inside the context raises KeyboardInterrupt."""

    def test_sigterm_inside_context_raises_keyboard_interrupt(self) -> None:
        """os.kill(self, SIGTERM) inside the context raises KeyboardInterrupt.

        Why: This is the core contract — SIGTERM must unwind the Python stack
             like Ctrl-C does, so finally-based subprocess cleanup runs.
        What: Enters the context, sends SIGTERM to the current process, asserts
              KeyboardInterrupt propagates out of the `with` block.
        Test: pytest.raises(KeyboardInterrupt) wraps the whole context.
        """
        with pytest.raises(KeyboardInterrupt):
            with sigterm_as_keyboard_interrupt():
                os.kill(os.getpid(), signal.SIGTERM)


class TestHandlerRestoration:
    """The previous SIGTERM handler is always restored on exit."""

    def test_previous_handler_restored_after_normal_exit(self) -> None:
        """Exiting the context normally restores the prior SIGTERM handler.

        Why: The guard must be scoped — commands other than the wrapped render
             command (e.g. a later `serve` invocation in the same process)
             must not inherit the KeyboardInterrupt-raising handler.
        What: Records signal.getsignal(SIGTERM) before entering, enters and
              exits the context with no exception, asserts the handler is
              back to the recorded value.
        Test: signal.getsignal(SIGTERM) is previous after the `with` block.
        """
        previous = signal.getsignal(signal.SIGTERM)
        with sigterm_as_keyboard_interrupt():
            assert signal.getsignal(signal.SIGTERM) is not previous
        assert signal.getsignal(signal.SIGTERM) is previous

    def test_previous_handler_restored_after_exception(self) -> None:
        """An exception raised inside the context still restores the handler.

        Why: Cleanup must happen on every exit path, not just the happy path —
             mirrors the finally-based guarantee the caller relies on.
        What: Raises RuntimeError inside the context; asserts the handler is
              restored despite the exception propagating.
        Test: signal.getsignal(SIGTERM) is previous after the raise.
        """
        previous = signal.getsignal(signal.SIGTERM)
        with pytest.raises(RuntimeError, match="boom"):
            with sigterm_as_keyboard_interrupt():
                raise RuntimeError("boom")
        assert signal.getsignal(signal.SIGTERM) is previous

    def test_custom_previous_handler_is_restored_not_reset_to_default(self) -> None:
        """A custom handler installed before the context is restored verbatim.

        Why: Proves the guard saves/restores the actual previous handler rather
             than assuming SIG_DFL — important since a caller (or test runner)
             may already have its own SIGTERM handler installed.
        What: Installs a no-op custom handler, enters/exits the guard, asserts
              the custom handler (not SIG_DFL) is back in place; restores
              SIG_DFL itself afterward to avoid leaking state to other tests.
        Test: signal.getsignal(SIGTERM) is custom_handler after the context.
        """

        def _custom_handler(signum: int, frame: FrameType | None) -> None:
            pass

        signal.signal(signal.SIGTERM, _custom_handler)
        try:
            with sigterm_as_keyboard_interrupt():
                assert signal.getsignal(signal.SIGTERM) is not _custom_handler
            assert signal.getsignal(signal.SIGTERM) is _custom_handler
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
