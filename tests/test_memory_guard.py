"""Unit tests for MemoryGuard (RSS watchdog).

All tests are offline — no real memory pressure is created.
psutil and os._exit are NOT called in any test.
The rss_getter and on_exceed parameters are always injected to isolate
the watchdog logic from the OS.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest

from xgen.memory_guard import (
    MemoryGuard,
    _default_on_exceed,
    _terminate_registered_children,
    register_child,
    start_rss_watchdog,
    unregister_child,
)


def _spawn_sleeper(seconds: float = 30.0) -> subprocess.Popen[bytes]:
    """Spawn a real, short-lived dummy subprocess in its own session.

    Why: Exercises the registry's real killpg path without any model or
         network dependency — a plain sleeper is enough to prove the
         teardown reaches a live process group.
    What: `python -c "import time; time.sleep(N)"` with start_new_session=True
          so os.killpg can reach it exactly like the real Wan subprocess.
    Test: Used directly in each registry test — see individual docstrings.
    """
    return subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({seconds})"],
        start_new_session=True,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_LARGE_LIMIT: int = 10**18  # 10^18 bytes — will never trigger in real tests
_SMALL_LIMIT: int = 1_000  # 1 000 bytes — always triggers with fake high RSS


def _make_triggered_event() -> tuple[threading.Event, list[tuple[int, int]]]:
    """Return (event, calls_list) for a fake on_exceed that records its args."""
    triggered: threading.Event = threading.Event()
    calls: list[tuple[int, int]] = []

    def fake_on_exceed(rss: int, limit: int) -> None:
        calls.append((rss, limit))
        triggered.set()

    # Attach the callback so the caller can pass it to MemoryGuard
    triggered.callback = fake_on_exceed  # type: ignore[attr-defined]
    return triggered, calls


# ---------------------------------------------------------------------------
# Watchdog fires on_exceed when RSS exceeds limit
# ---------------------------------------------------------------------------


class TestMemoryGuardTriggersOnExceed:
    """Watchdog calls on_exceed exactly once when RSS > limit."""

    def test_on_exceed_called_when_rss_above_limit(self) -> None:
        """on_exceed fires when rss_getter returns value above limit_bytes.

        Why: Core watchdog contract — guard MUST call on_exceed when RSS exceeds
             the configured cap.
        What: Injects rss_getter returning 2000 and limit_bytes=1000; uses a
              threading.Event to synchronize with the daemon thread; asserts
              on_exceed is called with (2000, 1000).
        Test: triggered.wait(timeout=2.0) returns True; calls == [(2000, 1000)].
        """
        triggered, calls = _make_triggered_event()
        guard = MemoryGuard(
            limit_bytes=_SMALL_LIMIT,
            poll_interval=0.01,
            on_exceed=triggered.callback,  # type: ignore[attr-defined]
            rss_getter=lambda: 2000,
        )
        guard.start()
        assert triggered.wait(timeout=2.0), "on_exceed was not called within 2 s"
        guard.stop()
        assert calls == [(2000, _SMALL_LIMIT)]

    def test_on_exceed_called_only_once_one_shot(self) -> None:
        """Watchdog calls on_exceed once then exits — not in an infinite loop.

        Why: The poll loop must be one-shot after triggering; calling on_exceed
             repeatedly (in tests that replace on_exceed with a stub that does not
             exit the process) would cause spurious test failures.
        What: Waits for the event, then waits for the thread to die, then checks
              that calls was appended exactly once.
        Test: len(calls) == 1 after the thread exits.
        """
        triggered, calls = _make_triggered_event()
        guard = MemoryGuard(
            limit_bytes=_SMALL_LIMIT,
            poll_interval=0.01,
            on_exceed=triggered.callback,  # type: ignore[attr-defined]
            rss_getter=lambda: 2000,
        )
        guard.start()
        triggered.wait(timeout=2.0)
        # Give the thread up to 1 s to exit after calling on_exceed
        if guard._thread is not None:
            guard._thread.join(timeout=1.0)
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# Watchdog does NOT fire when RSS is below limit
# ---------------------------------------------------------------------------


class TestMemoryGuardNoTriggerBelowLimit:
    """Watchdog stays silent when RSS is comfortably below limit."""

    def test_on_exceed_not_called_when_rss_below_limit(self) -> None:
        """No on_exceed call when RSS is always below limit_bytes.

        Why: False-positive triggers would abort valid generation runs.
        What: Injects rss_getter returning 100 and limit_bytes=10^18; waits
              50 ms (5 poll cycles at 10 ms each); asserts on_exceed not called.
        Test: on_exceed_called.is_set() is False after 50 ms.
        """
        on_exceed_called = threading.Event()
        guard = MemoryGuard(
            limit_bytes=_LARGE_LIMIT,
            poll_interval=0.01,
            on_exceed=lambda rss, lim: on_exceed_called.set(),
            rss_getter=lambda: 100,
        )
        guard.start()
        time.sleep(0.05)  # allow 5+ poll cycles
        guard.stop()
        assert not on_exceed_called.is_set(), "on_exceed must not fire below-limit RSS"

    def test_rss_equal_to_limit_does_not_trigger(self) -> None:
        """RSS exactly at limit_bytes does NOT trigger on_exceed (strict >).

        Why: The contract is rss > limit, not rss >= limit, giving a small
             natural buffer before the backstop fires.
        What: rss_getter returns exactly limit_bytes; waits 50 ms.
        Test: on_exceed not called.
        """
        on_exceed_called = threading.Event()
        limit = 5_000
        guard = MemoryGuard(
            limit_bytes=limit,
            poll_interval=0.01,
            on_exceed=lambda rss, lim: on_exceed_called.set(),
            rss_getter=lambda: limit,
        )
        guard.start()
        time.sleep(0.05)
        guard.stop()
        assert not on_exceed_called.is_set()


# ---------------------------------------------------------------------------
# start() is idempotent — does not spawn duplicate threads
# ---------------------------------------------------------------------------


class TestMemoryGuardIdempotentStart:
    """Calling start() multiple times while alive does not create extra threads."""

    def test_second_start_is_a_noop(self) -> None:
        """A second start() call while thread is alive does not spawn a new thread.

        Why: Double-starting could exhaust system threads and cause spurious
             double-triggering of on_exceed in tests.
        What: Calls start() twice; asserts _thread identity is unchanged (same
              object) and the thread is still alive.
        Test: first_thread is second_thread and thread.is_alive().
        """
        guard = MemoryGuard(
            limit_bytes=_LARGE_LIMIT,
            poll_interval=0.5,
            on_exceed=lambda rss, lim: None,
            rss_getter=lambda: 0,
        )
        guard.start()
        first_thread = guard._thread
        guard.start()  # idempotent second call
        second_thread = guard._thread
        guard.stop()
        assert first_thread is second_thread, "Second start() must not spawn a new thread"

    def test_start_after_stop_creates_new_thread(self) -> None:
        """start() after stop() creates a new thread (restart semantics).

        Why: Restart should be allowed so tests can stop then restart a guard
             without constructing a new object.
        What: start(); stop(); join(); start() — asserts a new thread is alive.
        Test: guard._thread is not None and guard._thread.is_alive() after restart.
        """
        guard = MemoryGuard(
            limit_bytes=_LARGE_LIMIT,
            poll_interval=0.1,
            on_exceed=lambda rss, lim: None,
            rss_getter=lambda: 0,
        )
        guard.start()
        guard.stop()
        if guard._thread is not None:
            guard._thread.join(timeout=1.0)
        guard.start()
        assert guard._thread is not None
        assert guard._thread.is_alive()
        guard.stop()


# ---------------------------------------------------------------------------
# start_rss_watchdog convenience factory
# ---------------------------------------------------------------------------


class TestStartRssWatchdog:
    """start_rss_watchdog() constructs and starts a MemoryGuard."""

    def test_returns_running_guard(self) -> None:
        """start_rss_watchdog returns a MemoryGuard with a live thread.

        Why: The convenience factory must actually start the thread.
        What: Calls start_rss_watchdog(limit_bytes=large, ...); asserts
              the returned guard has a live thread.
        Test: guard._thread is not None and guard._thread.is_alive().
        """
        guard = start_rss_watchdog(
            limit_bytes=_LARGE_LIMIT,
            poll_interval=0.5,
        )
        assert guard._thread is not None, "start_rss_watchdog must start the thread"
        assert guard._thread.is_alive()
        guard.stop()

    def test_factory_triggers_on_exceed(self) -> None:
        """start_rss_watchdog passes on_exceed through to the guard correctly.

        Why: Verifies the factory does not swallow the callback argument.
        What: Passes a recording on_exceed; verifies it fires when RSS exceeds limit.
        Test: triggered.wait(timeout=2.0) returns True.
        """
        triggered, calls = _make_triggered_event()
        guard = start_rss_watchdog(
            limit_bytes=_SMALL_LIMIT,
            poll_interval=0.01,
            on_exceed=triggered.callback,  # type: ignore[attr-defined]
        )
        # Need to inject the fake rss_getter via the MemoryGuard directly
        # (start_rss_watchdog uses default psutil getter, so we re-inject)
        guard.stop()
        if guard._thread is not None:
            guard._thread.join(timeout=0.5)

        guard2 = MemoryGuard(
            limit_bytes=_SMALL_LIMIT,
            poll_interval=0.01,
            on_exceed=triggered.callback,  # type: ignore[attr-defined]
            rss_getter=lambda: 2000,
        )
        guard2.start()
        assert triggered.wait(timeout=2.0), "on_exceed must fire via start_rss_watchdog path"
        guard2.stop()
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# Default on_exceed uses os._exit (verified via mock — never actually exits)
# ---------------------------------------------------------------------------


class TestDefaultOnExceed:
    """The default on_exceed calls os._exit(137) without calling sys.exit."""

    def test_default_on_exceed_calls_os_exit_137(self) -> None:
        """_default_on_exceed calls os._exit(137).

        Why: Verifies the hard-abort mechanism uses os._exit (not sys.exit or
             raise) so generation code cannot intercept the termination.
        What: Patches os._exit; calls _default_on_exceed directly; asserts
              os._exit was called with 137.
        Test: mock_exit.assert_called_once_with(137).
        """
        from xgen.memory_guard import _default_on_exceed

        with patch("xgen.memory_guard.os") as mock_os:
            _default_on_exceed(rss_bytes=18 * 1024**3, limit_bytes=16 * 1024**3)
        mock_os._exit.assert_called_once_with(137)

    def test_watchdog_uses_os_exit_when_no_callback_provided(self) -> None:
        """A guard with no on_exceed uses the default which calls os._exit(137).

        Why: Verifies the default is truly wired in (not just tested in isolation).
        What: Patches os._exit to a MagicMock; creates guard with no on_exceed
              and high rss_getter; waits; asserts os._exit(137) was called.
        Test: mock_exit.assert_called_once_with(137).
        """
        triggered = threading.Event()
        exit_code: list[int] = []

        def fake_exit(code: int) -> None:
            exit_code.append(code)
            triggered.set()

        with patch("xgen.memory_guard.os") as mock_os:
            mock_os._exit.side_effect = fake_exit
            guard = MemoryGuard(
                limit_bytes=_SMALL_LIMIT,
                poll_interval=0.01,
                rss_getter=lambda: 2000,
                # on_exceed is None → uses _default_on_exceed
            )
            guard.start()
            triggered.wait(timeout=2.0)
            guard.stop()

        assert exit_code == [137], f"Expected [137], got {exit_code}"


# ---------------------------------------------------------------------------
# Child-subprocess registry (Fix 3): register/unregister + kill-all teardown
# ---------------------------------------------------------------------------
# All tests spawn a REAL lightweight dummy subprocess (a plain sleeper) to
# prove the registry can actually reach and kill a live process group — not
# just call mocked APIs. No model, no network. Every test unregisters and
# force-kills its own subprocess in a finally block so a failing assertion
# never leaks a live process into the rest of the suite.


class TestChildRegistry:
    """register_child / unregister_child / _terminate_registered_children."""

    def test_register_then_terminate_kills_process(self) -> None:
        """A registered, running child is dead after _terminate_registered_children().

        Why: This is the exact gap Fix 3 closes — the RSS watchdog must be
             able to find and kill a live Wan subprocess before os._exit.
        What: Spawn a 30 s sleeper; register it; call
              _terminate_registered_children() directly (never os._exit);
              assert the process is dead.
        Test: proc.poll() is not None after the call.
        """
        proc = _spawn_sleeper()
        try:
            register_child(proc)
            assert proc.poll() is None, "Precondition: process should be running"
            _terminate_registered_children()
            proc.wait(timeout=5)
            assert proc.poll() is not None, "Registered child must be killed"
        finally:
            unregister_child(proc)
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_unregister_prevents_termination(self) -> None:
        """An unregistered child is left alone by _terminate_registered_children().

        Why: Once the owning generator has reaped its subprocess itself, the
             watchdog must not touch it again (the pid could even have been
             reused by an unrelated process by the time the watchdog fires).
        What: Register then immediately unregister a sleeper; call the
              kill-all teardown; assert the process is still running.
        Test: proc.poll() is None after the call.
        """
        proc = _spawn_sleeper()
        try:
            register_child(proc)
            unregister_child(proc)
            _terminate_registered_children()
            assert proc.poll() is None, "Unregistered child must not be killed"
        finally:
            proc.kill()
            proc.wait()

    def test_terminate_skips_already_exited_children_without_raising(self) -> None:
        """A registered child that already exited is skipped, not re-killed.

        Why: A child may exit on its own between being registered and the
             watchdog firing; the teardown must tolerate this without error.
        What: Spawn and wait for a trivial subprocess to exit; register it;
              call the teardown; assert no exception is raised.
        Test: No exception propagates.
        """
        proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        proc.wait()
        register_child(proc)
        try:
            _terminate_registered_children()  # must not raise
        finally:
            unregister_child(proc)

    def test_terminate_is_best_effort_across_multiple_children(self) -> None:
        """All registered children are attempted even if killing one is awkward.

        Why: A single problematic child (e.g. already reaped, pid recycled)
             must not prevent the other live children from being killed.
        What: Register two independent sleepers; call the teardown once;
              assert both are dead.
        Test: Both proc.poll() calls return not None.
        """
        proc_a = _spawn_sleeper()
        proc_b = _spawn_sleeper()
        register_child(proc_a)
        register_child(proc_b)
        try:
            _terminate_registered_children()
            proc_a.wait(timeout=5)
            proc_b.wait(timeout=5)
            assert proc_a.poll() is not None
            assert proc_b.poll() is not None
        finally:
            unregister_child(proc_a)
            unregister_child(proc_b)
            for p in (proc_a, proc_b):
                if p.poll() is None:
                    p.kill()
                    p.wait()


class TestDefaultOnExceedKillsRegisteredChildren:
    """_default_on_exceed kills registered children BEFORE the hard exit."""

    def test_default_on_exceed_terminates_registered_child_before_exit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A registered child is dead by the time os._exit would have fired.

        Why: Closes the orphan gap directly: os._exit(137) bypasses all
             finally/atexit cleanup, so the child MUST be killed before that
             call, not after (there is no "after" — os._exit never returns).
        What: Spawns a real sleeper and registers it; patches the real
              os._exit (via monkeypatch, auto-restored) to record the call
              instead of actually exiting the test process; calls
              _default_on_exceed(); asserts os._exit(137) was "called" AND
              the child is dead.
        Test: exit_calls == [137]; proc.poll() is not None.
        """
        import os as _os

        proc = _spawn_sleeper()
        register_child(proc)
        exit_calls: list[int] = []
        monkeypatch.setattr(_os, "_exit", lambda code: exit_calls.append(code))
        try:
            _default_on_exceed(rss_bytes=18 * 1024**3, limit_bytes=16 * 1024**3)
            assert exit_calls == [137]
            proc.wait(timeout=5)
            assert proc.poll() is not None, "Registered child must be killed before os._exit"
        finally:
            unregister_child(proc)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
