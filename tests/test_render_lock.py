"""Tests for xgen.render_lock — machine-global single-instance render lock.

All tests are offline: no MLX, no model downloads, no GPU.
The lock file is placed in tmp_path via XGEN_RENDER_LOCK_PATH monkeypatch.
"""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def lock_path(tmp_path: Path) -> Path:
    """Return a per-test lock file path inside tmp_path."""
    return tmp_path / "test-render.lock"


def _make_config(lock_path: Path, enabled: bool = True) -> object:
    """Build a minimal AppConfig-like object with render_lock fields.

    Why: Avoids constructing a real AppConfig (which reads env + .env) in
         every test while still satisfying the render_lock() type signature.
    What: Returns a simple namespace object with render_lock_path and
         render_lock_enabled set as specified.
    Test: Used by all test functions; if render_lock() accesses other fields,
         the test will raise AttributeError (a clear failure signal).
    """

    class _FakeConfig:
        pass

    cfg = _FakeConfig()
    cfg.render_lock_path = lock_path  # type: ignore[attr-defined]
    cfg.render_lock_enabled = enabled  # type: ignore[attr-defined]
    return cfg


# ---------------------------------------------------------------------------
# Module import: no MLX side effects
# ---------------------------------------------------------------------------


class TestModuleImport:
    """render_lock imports cleanly without triggering MLX or mflux."""

    def test_import_does_not_import_mlx(self) -> None:
        """Importing render_lock must not pull in mlx.core or mflux.

        Why: CLI --help must stay fast; MLX import forces Metal GPU init.
        What: Checks sys.modules after import for mlx/mflux keys.
        Test: Assert 'mlx' and 'mflux' are absent from sys.modules after
             importing xgen.render_lock (they may already be absent — that's fine).
        """
        # Guard: even if mlx was already in sys.modules, the import of
        # render_lock itself must not add new mlx/mflux entries.
        before = set(k for k in sys.modules if k.startswith(("mlx", "mflux")))
        import xgen.render_lock  # noqa: F401

        after = set(k for k in sys.modules if k.startswith(("mlx", "mflux")))
        new_entries = after - before
        assert not new_entries, f"render_lock import pulled in MLX/mflux: {new_entries}"

    def test_render_lock_function_callable(self) -> None:
        """render_lock is a callable context manager factory.

        Why: Smoke-tests that the public API surface exists and is callable.
        What: Imports render_lock; asserts it is callable.
        Test: callable(render_lock) is True.
        """
        from xgen.render_lock import render_lock

        assert callable(render_lock)


# ---------------------------------------------------------------------------
# Mutual exclusion via LOCK_NB on a second fd
# ---------------------------------------------------------------------------


class TestMutualExclusion:
    """Two concurrent acquires cannot overlap (LOCK_EX semantics)."""

    def test_second_fd_cannot_get_lock_while_held(self, lock_path: Path) -> None:
        """A second fd gets BlockingIOError while the lock is held.

        Why: Core correctness requirement — proves mutual exclusion without
             spawning a subprocess or blocking indefinitely.
        What: Enters render_lock context (first fd holds LOCK_EX). Opens a
             second fd on the same file and attempts LOCK_EX|LOCK_NB. Asserts
             BlockingIOError is raised (lock is busy).
        Test: BlockingIOError raised on second fd attempt; no assertion on timing.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            # Lock is held. A second independent fd must fail immediately.
            fd2 = os.open(str(lock_path), os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd2)

    def test_second_fd_succeeds_after_release(self, lock_path: Path) -> None:
        """A non-blocking acquire succeeds once the first holder releases.

        Why: Verifies the lock is properly released on context manager exit.
        What: Enters and exits render_lock; then opens a second fd and asserts
             LOCK_EX|LOCK_NB succeeds.
        Test: No BlockingIOError; flock returns normally; LOCK_UN to clean up.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            pass  # acquire and immediately release

        fd2 = os.open(str(lock_path), os.O_RDWR)
        try:
            # Should not raise — lock is free.
            fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd2, fcntl.LOCK_UN)
        finally:
            os.close(fd2)


# ---------------------------------------------------------------------------
# PID written to lock file on acquire
# ---------------------------------------------------------------------------


class TestPidWritten:
    """The current process PID is written to the lock file after acquiring."""

    def test_pid_in_lock_file(self, lock_path: Path) -> None:
        """Lock file contains str(os.getpid()) while the lock is held.

        Why: Waiters read the lock file to display 'waiting on PID X' messages.
             If PID is absent, the waiting message degrades silently.
        What: Enters render_lock context; reads lock_path; asserts
             str(os.getpid()) appears in the file content.
        Test: assert str(os.getpid()) in content.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            content = lock_path.read_text(encoding="utf-8")
            assert str(os.getpid()) in content, (
                f"PID {os.getpid()} not found in lock file; got: {content!r}"
            )

    def test_started_timestamp_in_lock_file(self, lock_path: Path) -> None:
        """Lock file contains a 'Started:' ISO timestamp line.

        Why: The timestamp lets a waiter show how long the holder has been
             running, which helps users decide whether to wait or interrupt.
        What: Enters render_lock context; reads lock_path; asserts 'Started:'
             prefix appears in the file content.
        Test: assert 'Started:' in content.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            content = lock_path.read_text(encoding="utf-8")
            assert "Started:" in content, f"No 'Started:' line in lock file; got: {content!r}"

    def test_lock_file_cleared_after_release(self, lock_path: Path) -> None:
        """The lock file persists after release (kernel keeps the inode).

        Why: Documents expected behaviour: the file itself is not deleted on
             release, only the flock is cleared. This is intentional — the
             next acquirer truncates and rewrites it.
        What: Acquires, releases. Asserts the file still exists (it was created).
        Test: lock_path.exists() is True after the context manager exits.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            pass
        assert lock_path.exists()


# ---------------------------------------------------------------------------
# Cross-process queue — real subprocess, no GPU
# ---------------------------------------------------------------------------

#: Helper script: acquires the flock, sleeps, releases. No MLX import.
_HELPER_SCRIPT = """\
import fcntl, os, sys, time, pathlib

lock_path = sys.argv[1]
hold_secs = float(sys.argv[2])

pathlib.Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
fd = os.open(lock_path, os.O_CREAT | os.O_RDWR)
fcntl.flock(fd, fcntl.LOCK_EX)
info = f"PID: {os.getpid()}\\nStarted: holder\\n"
os.write(fd, info.encode())
os.fsync(fd)

print("LOCK_HELD", flush=True)
time.sleep(hold_secs)

fcntl.flock(fd, fcntl.LOCK_UN)
os.close(fd)
print("LOCK_RELEASED", flush=True)
"""


class TestCrossProcessQueue:
    """render_lock blocks a second process until the first releases."""

    def test_second_process_waits_for_first(self, lock_path: Path) -> None:
        """Parent waits ≥ hold_secs for the subprocess to release.

        Why: Proves cross-process mutual exclusion end-to-end without any
             GPU code. Two real processes, same flock file.
        What: Spawns a subprocess that holds the lock for ~0.5 s. Parent
             then calls render_lock (blocking) and measures elapsed time.
             Asserts elapsed ≥ 0.4 s (80 % of hold time to tolerate jitter).
        Test: elapsed >= 0.4.
        """
        from xgen.render_lock import render_lock

        hold_secs = 0.5
        helper = subprocess.Popen(
            [sys.executable, "-c", _HELPER_SCRIPT, str(lock_path), str(hold_secs)],
            stdout=subprocess.PIPE,
        )
        assert helper.stdout is not None

        # Wait until the child signals it holds the lock.
        line = helper.stdout.readline()
        assert line.strip() == b"LOCK_HELD", f"unexpected output: {line!r}"

        cfg = _make_config(lock_path)
        t0 = time.monotonic()
        with render_lock(cfg):  # type: ignore[arg-type]
            elapsed = time.monotonic() - t0

        helper.wait(timeout=5)
        assert elapsed >= 0.4, (
            f"render_lock did not wait long enough ({elapsed:.3f}s < 0.4s); "
            "the lock may not have been held by the subprocess."
        )

    def test_waiting_message_printed_to_stderr(
        self, lock_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A friendly waiting message is printed to stderr when queued.

        Why: User-facing feedback — without a message, a locked process looks
             like a hang with no indication of why.
        What: Subprocess holds lock; parent calls render_lock; captures stderr;
             asserts 'waiting' appears in the message.
        Test: assert 'waiting' in captured.err (case-insensitive).
        """
        from xgen.render_lock import render_lock

        hold_secs = 0.5
        helper = subprocess.Popen(
            [sys.executable, "-c", _HELPER_SCRIPT, str(lock_path), str(hold_secs)],
            stdout=subprocess.PIPE,
        )
        assert helper.stdout is not None

        line = helper.stdout.readline()
        assert line.strip() == b"LOCK_HELD"

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            pass

        helper.wait(timeout=5)
        captured = capsys.readouterr()
        assert "waiting" in captured.err.lower(), (
            f"Expected 'waiting' in stderr; got: {captured.err!r}"
        )


# ---------------------------------------------------------------------------
# on_wait observer hook (Stage 2 debug-logging support)
# ---------------------------------------------------------------------------


class TestOnWaitHook:
    """render_lock(config, on_wait=...) fires exactly when contention is real."""

    def test_on_wait_fires_when_queued_behind_another_process(self, lock_path: Path) -> None:
        """Why: The develop pipeline's debug logger needs to record "this run
             waited on another render" without polling or scraping stderr —
             on_wait is the one observation point for that.
        What: Subprocess holds the lock; parent calls
             render_lock(cfg, on_wait=...); asserts the callback fired
             exactly once, strictly BEFORE the context body ran.
        Test: on_wait call count == 1; recorded before the yielded body ran.
        """
        from xgen.render_lock import render_lock

        hold_secs = 0.5
        helper = subprocess.Popen(
            [sys.executable, "-c", _HELPER_SCRIPT, str(lock_path), str(hold_secs)],
            stdout=subprocess.PIPE,
        )
        assert helper.stdout is not None
        line = helper.stdout.readline()
        assert line.strip() == b"LOCK_HELD"

        events: list[str] = []
        cfg = _make_config(lock_path)
        with render_lock(cfg, on_wait=lambda: events.append("waited")):  # type: ignore[arg-type]
            events.append("body")

        helper.wait(timeout=5)
        assert events == ["waited", "body"]

    def test_on_wait_not_called_when_lock_is_uncontended(self, lock_path: Path) -> None:
        """Why: on_wait must never fire for an uncontended acquire — a
             debug log would falsely report a queue wait that never happened.
        What: Enters render_lock with no other holder; asserts on_wait is
             never called.
        Test: call count == 0.
        """
        from xgen.render_lock import render_lock

        calls: list[int] = []
        cfg = _make_config(lock_path)
        with render_lock(cfg, on_wait=lambda: calls.append(1)):  # type: ignore[arg-type]
            pass
        assert calls == []

    def test_on_wait_omitted_is_the_default(self, lock_path: Path) -> None:
        """Why: Every pre-existing call site (dispatch.py, cli.py, etc.) calls
             render_lock(config) with no on_wait — that must keep working
             unchanged.
        What: Enters render_lock(cfg) with no on_wait argument at all.
        Test: No exception raised.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            pass


# ---------------------------------------------------------------------------
# Disable escape hatch
# ---------------------------------------------------------------------------


class TestDisableEscapeHatch:
    """render_lock_enabled=False makes the context manager a no-op."""

    def test_disabled_lock_allows_concurrent_acquires(self, lock_path: Path) -> None:
        """Two simultaneous acquires succeed when render_lock_enabled=False.

        Why: The disable flag is a safety valve for supervisors that serialise
             renders externally (e.g. CI, automated pipelines).
        What: Enters two nested render_lock contexts (both disabled). Asserts
             neither raises and both yield without blocking.
        Test: Both context managers entered without error; inner fd check shows
             no LOCK_EX on the file (because no flock was ever called).
        """
        from xgen.render_lock import render_lock

        disabled_cfg = _make_config(lock_path, enabled=False)

        outer_entered = False
        inner_entered = False

        with render_lock(disabled_cfg):  # type: ignore[arg-type]
            outer_entered = True
            with render_lock(disabled_cfg):  # type: ignore[arg-type]
                inner_entered = True

        assert outer_entered
        assert inner_entered
        # Lock file must NOT have been created (no-op skips file creation).
        assert not lock_path.exists(), "Lock file was created even though render_lock_enabled=False"

    def test_disabled_lock_returns_without_touching_file(self, lock_path: Path) -> None:
        """No file is created or read when render_lock_enabled=False.

        Why: The no-op path must be completely inert — no filesystem side
             effects, no fcntl calls.
        What: Enters render_lock with enabled=False; asserts lock_path absent.
        Test: lock_path.exists() is False after context exit.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path, enabled=False)
        with render_lock(cfg):  # type: ignore[arg-type]
            pass
        assert not lock_path.exists()


# ---------------------------------------------------------------------------
# Kernel auto-release on SIGKILL (stale lock impossible)
# ---------------------------------------------------------------------------


class TestKernelAutoRelease:
    """Kernel releases the flock when the holder process is killed."""

    def test_sigkill_releases_lock(self, lock_path: Path) -> None:
        """After SIGKILLing the holder, a new acquire succeeds immediately.

        Why: The key safety property of advisory flocks — even a hard kill
             cannot leave a stale lock. Proves no manual cleanup is needed.
        What: Spawns subprocess that holds the lock indefinitely. SIGKILLs it.
             Parent then acquires LOCK_EX|LOCK_NB and asserts success.
        Test: No BlockingIOError after killing the holder; elapsed < 1.0 s.
        """
        # Subprocess holds lock for 60 s (we will kill it before it releases).
        helper = subprocess.Popen(
            [sys.executable, "-c", _HELPER_SCRIPT, str(lock_path), "60"],
            stdout=subprocess.PIPE,
        )
        assert helper.stdout is not None

        line = helper.stdout.readline()
        assert line.strip() == b"LOCK_HELD"

        # Kill the holder abruptly — kernel must auto-release the flock.
        helper.send_signal(signal.SIGKILL)
        helper.wait(timeout=3)

        # Non-blocking acquire must now succeed (no BlockingIOError).
        fd = os.open(str(lock_path), os.O_RDWR)
        try:
            t0 = time.monotonic()
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            elapsed = time.monotonic() - t0
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

        assert elapsed < 1.0, f"Acquire after SIGKILL took {elapsed:.3f}s — may indicate stale lock"

    def test_context_manager_releases_on_normal_exit(self, lock_path: Path) -> None:
        """Normal context-manager exit (no exception) releases the lock.

        Why: Baseline correctness — the normal-release path must work before
             testing edge cases like SIGKILL.
        What: Enters then exits render_lock; asserts a new LOCK_NB acquire
             succeeds without any kill involved.
        Test: No BlockingIOError on fresh fd after context exit.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            pass

        fd = os.open(str(lock_path), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


# ---------------------------------------------------------------------------
# _read_holder_info and _write_holder_info unit tests
# ---------------------------------------------------------------------------


class TestNonBlockingAcquire:
    """render_lock(config, blocking=False) — RenderLockBusy instead of blocking forever.

    This is the P0-hotfix regression coverage: before this fix,
    xgen.warm_manager._ensure_warm_locked always called the BLOCKING
    render_lock(), so a worker thread calling it while another process held
    the lock parked in fcntl.flock(LOCK_EX) forever. blocking=False gives
    callers a way to attempt the lock and get an immediate, catchable answer.
    """

    def test_raises_render_lock_busy_when_externally_held(self, lock_path: Path) -> None:
        """A non-blocking acquire raises RenderLockBusy promptly when another
        fd (simulating another process) holds LOCK_EX.

        Why: The core correctness requirement for Part 1 — the whole point
             of blocking=False is that it must never park the calling thread.
        What: A second, independent fd takes LOCK_EX on lock_path (simulating
             another process holding the render lock). render_lock(cfg,
             blocking=False) is then entered; asserts RenderLockBusy is
             raised, and that this happens promptly (well under a
             hypothetical hang).
        Test: pytest.raises(RenderLockBusy); elapsed < 1.0s.
        """
        from xgen.render_lock import RenderLockBusy, render_lock

        holder_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        fcntl.flock(holder_fd, fcntl.LOCK_EX)
        try:
            cfg = _make_config(lock_path)
            t0 = time.monotonic()
            with pytest.raises(RenderLockBusy):
                with render_lock(cfg, blocking=False):  # type: ignore[arg-type]
                    pytest.fail("body must not run when the lock is busy")
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0, f"non-blocking acquire took {elapsed:.3f}s — it blocked"
        finally:
            fcntl.flock(holder_fd, fcntl.LOCK_UN)
            os.close(holder_fd)

    def test_succeeds_when_lock_is_free(self, lock_path: Path) -> None:
        """A non-blocking acquire succeeds normally when nothing else holds the lock.

        Why: blocking=False must behave identically to blocking=True in the
             uncontended case — it is not a "probe only" mode.
        What: Enters render_lock(cfg, blocking=False) with no other holder;
             asserts the body runs and the PID is written to the lock file.
        Test: body_ran is True; PID present in lock file.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        body_ran = False
        with render_lock(cfg, blocking=False):  # type: ignore[arg-type]
            body_ran = True
            content = lock_path.read_text(encoding="utf-8")
            assert str(os.getpid()) in content
        assert body_ran

    def test_reentrant_acquire_succeeds_even_when_lock_is_busy_to_others(
        self, lock_path: Path
    ) -> None:
        """A non-blocking re-entrant acquire (this process already holds the
        lock) succeeds — it must NOT be confused with cross-process contention.

        Why: Critical re-entrancy requirement — the non-blocking path must
             share the SAME process-wide depth counter as the blocking path.
             A nested render_lock(blocking=False) call inside an outer
             render_lock() must re-enter (depth > 0), never attempt a second
             OS-level flock (which would self-deadlock) and never raise
             RenderLockBusy against itself.
        What: Enters an outer blocking render_lock(cfg). While held, enters
             an inner render_lock(cfg, blocking=False). Asserts no exception
             is raised and the inner body runs.
        Test: No RenderLockBusy raised; inner body executes.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        inner_ran = False
        with render_lock(cfg):  # type: ignore[arg-type]  # outer: blocking (default)
            with render_lock(cfg, blocking=False):  # type: ignore[arg-type]  # inner: non-blocking
                inner_ran = True
        assert inner_ran, "re-entrant non-blocking acquire did not run its body"

    def test_reentrant_acquire_non_blocking_outer_too(self, lock_path: Path) -> None:
        """Both outer AND inner acquires can be non-blocking when uncontended,
        and the inner re-enters rather than opening a second OS lock.

        Why: Exercises the depth==0 (outer) then depth>0 (inner) transition
             entirely within blocking=False, confirming the non-blocking path
             correctly manages ownership on its own, not just as a re-entrant
             rider on a blocking outer acquire.
        What: Two nested render_lock(cfg, blocking=False) calls, no external
             contention. Asserts both run without raising.
        Test: No exception; both bodies observed to run.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        outer_ran = False
        inner_ran = False
        with render_lock(cfg, blocking=False):  # type: ignore[arg-type]
            outer_ran = True
            with render_lock(cfg, blocking=False):  # type: ignore[arg-type]
                inner_ran = True
        assert outer_ran
        assert inner_ran

    def test_busy_raise_resets_depth_for_a_later_acquire(self, lock_path: Path) -> None:
        """After a RenderLockBusy, the depth counter is reset to 0 — a later
        acquire (once the external holder releases) must work normally.

        Why: Regression guard mirroring TestSentinelResetOnSetupFailure — a
             RenderLockBusy must be treated exactly like any other setup
             failure: the sentinel/depth must not be left stuck, or every
             future render_lock() call in this process would be corrupted.
        What: Externally holds the lock; a non-blocking acquire raises
             RenderLockBusy; releases the external hold; a fresh blocking
             acquire must succeed promptly and write the PID.
        Test: _get_depth() == 0 after the busy raise; subsequent acquire
             succeeds and writes PID.
        """
        from xgen.render_lock import RenderLockBusy, _get_depth, render_lock

        holder_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        fcntl.flock(holder_fd, fcntl.LOCK_EX)
        cfg = _make_config(lock_path)
        try:
            with pytest.raises(RenderLockBusy):
                with render_lock(cfg, blocking=False):  # type: ignore[arg-type]
                    pass
        finally:
            fcntl.flock(holder_fd, fcntl.LOCK_UN)
            os.close(holder_fd)

        assert _get_depth() == 0, f"depth stuck at {_get_depth()} after RenderLockBusy"

        with render_lock(cfg):  # type: ignore[arg-type]
            content = lock_path.read_text(encoding="utf-8")
            assert str(os.getpid()) in content

    def test_on_wait_is_never_called_in_non_blocking_mode(self, lock_path: Path) -> None:
        """on_wait must not fire for a non-blocking attempt — there is no
        blocking wait for it to precede.

        Why: on_wait's contract (see TestOnWaitHook) is "fires immediately
             before the blocking LOCK_EX call" — that call never happens in
             blocking=False mode, so on_wait must never fire either.
        What: Externally holds the lock; calls render_lock(cfg, on_wait=...,
             blocking=False); asserts RenderLockBusy is raised and on_wait
             was never called.
        Test: on_wait call count == 0.
        """
        from xgen.render_lock import RenderLockBusy, render_lock

        holder_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
        fcntl.flock(holder_fd, fcntl.LOCK_EX)
        calls: list[int] = []
        cfg = _make_config(lock_path)
        try:
            with pytest.raises(RenderLockBusy):
                with render_lock(cfg, on_wait=lambda: calls.append(1), blocking=False):  # type: ignore[arg-type]
                    pass
        finally:
            fcntl.flock(holder_fd, fcntl.LOCK_UN)
            os.close(holder_fd)
        assert calls == []


class TestHolderInfoHelpers:
    """Unit tests for the internal holder-info read/write helpers."""

    def test_write_then_read_pid(self, tmp_path: Path) -> None:
        """_write_holder_info writes the current PID; _read_holder_info reads it back.

        Why: These helpers are the core of the 'waiting on PID X' UX. If they
             disagree, the user-facing message would be wrong.
        What: Opens a tmp file, calls _write_holder_info, then _read_holder_info
             on the same fd (after seek). Asserts PID matches.
        Test: pid_str == str(os.getpid()).
        """
        from xgen.render_lock import _read_holder_info, _write_holder_info

        p = tmp_path / "holder.lock"
        fd = os.open(str(p), os.O_CREAT | os.O_RDWR)
        try:
            _write_holder_info(fd)
            pid_str, started_str = _read_holder_info(fd)
        finally:
            os.close(fd)

        assert pid_str == str(os.getpid()), f"PID mismatch: expected {os.getpid()}, got {pid_str!r}"
        assert started_str, "Started timestamp was empty"

    def test_read_holder_info_empty_file(self, tmp_path: Path) -> None:
        """_read_holder_info on an empty file returns ('', '').

        Why: A freshly created lock file (before any process writes to it)
             must not cause an error; it degrades gracefully to blank info.
        What: Opens a new empty file and calls _read_holder_info. Asserts
             both returned strings are empty.
        Test: pid_str == '' and started_str == ''.
        """
        from xgen.render_lock import _read_holder_info

        p = tmp_path / "empty.lock"
        fd = os.open(str(p), os.O_CREAT | os.O_RDWR)
        try:
            pid_str, started_str = _read_holder_info(fd)
        finally:
            os.close(fd)

        assert pid_str == ""
        assert started_str == ""


# ---------------------------------------------------------------------------
# Re-entrancy: nested render_lock() must not self-deadlock
# ---------------------------------------------------------------------------


class TestReentrancy:
    """Nested render_lock() calls within the same process must be safe no-ops.

    These tests catch the confirmed bug: a fresh fd's LOCK_EX blocked on the
    process's own LOCK_EX, causing permanent self-deadlock (EXIT=124 under
    `timeout 15`).
    """

    def test_nested_lock_completes_promptly_no_deadlock(self, lock_path: Path) -> None:
        """Nested render_lock() completes without blocking.

        Why: The critical regression test — nested acquire MUST NOT deadlock.
             Before the fix this would hang and be killed by timeout (EXIT=124).
        What: Runs outer render_lock, then inner render_lock on the same config.
             Uses a worker thread with a 2 s join timeout so the test FAILS
             (not hangs) if the inner acquire blocks.
        Test: thread.join(2.0); assert not thread.is_alive() (completed in time);
             assert inner_ran is True.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        inner_ran = threading.Event()
        exception_holder: list[BaseException] = []

        def _nested() -> None:
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    with render_lock(cfg):  # type: ignore[arg-type]
                        inner_ran.set()
            except BaseException as exc:  # noqa: BLE001
                exception_holder.append(exc)

        t = threading.Thread(target=_nested, daemon=True)
        t.start()
        t.join(timeout=2.0)

        assert not t.is_alive(), (
            "Nested render_lock() did not return within 2 s — "
            "self-deadlock regression! (was EXIT=124 before fix)"
        )
        assert inner_ran.is_set(), "Inner render_lock body never ran"
        assert not exception_holder, f"Unexpected exception in nested lock: {exception_holder}"

    def test_nested_lock_depth_counter_increments_and_decrements(self, lock_path: Path) -> None:
        """Re-entrancy guard depth counter tracks nesting correctly.

        Why: Proves mechanistically that the re-entrancy guard is active — the
             depth counter must increment on inner entry and decrement on inner
             exit so the outer acquire knows it is the real holder.
        What: Reads _get_depth() before, inside outer, inside inner, after
             inner exits (still in outer), and after outer exits. Asserts the
             sequence: 0 → 1 (outer) → 2 (inner) → 1 (after inner) → 0 (done).
        Test: depth sequence == [0, 1, 2, 1, 0].
        """
        from xgen.render_lock import _get_depth, render_lock

        cfg = _make_config(lock_path)
        depths: list[int] = []

        depths.append(_get_depth())  # 0: before outer
        with render_lock(cfg):  # type: ignore[arg-type]
            depths.append(_get_depth())  # 1: inside outer
            with render_lock(cfg):  # type: ignore[arg-type]
                depths.append(_get_depth())  # 2: inside inner
            depths.append(_get_depth())  # 3: after inner exited (still in outer)
        depths.append(_get_depth())  # 4: after outer exited

        assert depths == [
            0,
            1,
            2,
            1,
            0,
        ], f"Depth counter sequence mismatch: {depths!r}; expected [0, 1, 2, 1, 0]"

    def test_outer_lock_still_held_while_inner_active(self, lock_path: Path) -> None:
        """While the inner context is active, the outer flock is still held.

        Why: Proves the re-entrancy guard does NOT release the OS lock when
             the inner context exits — only the outermost exit should release.
        What: Enters outer render_lock; enters inner render_lock; while still
             inside the inner body, opens a fresh fd and asserts LOCK_NB fails
             (lock is still held). Then exits inner; asserts LOCK_NB still fails
             (outer is still held). Then exits outer; asserts LOCK_NB succeeds.
        Test: BlockingIOError inside inner; BlockingIOError after inner exits
             (outer still held); no BlockingIOError after outer exits.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)

        def _nb_acquire_raises() -> bool:
            """Return True if a fresh LOCK_NB attempt raises BlockingIOError."""
            fd2 = os.open(str(lock_path), os.O_RDWR)
            try:
                fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd2, fcntl.LOCK_UN)
                return False
            except BlockingIOError:
                return True
            finally:
                os.close(fd2)

        with render_lock(cfg):  # type: ignore[arg-type]
            with render_lock(cfg):  # type: ignore[arg-type]
                # Inside inner — outer flock must still be held.
                assert _nb_acquire_raises(), (
                    "Outer lock was released early (inside inner render_lock body)"
                )
            # Inner has exited — outer flock must STILL be held.
            assert _nb_acquire_raises(), (
                "Outer lock was released when inner render_lock exited (depth bug)"
            )

        # Both exited — lock must now be free.
        assert not _nb_acquire_raises(), "Lock was NOT released after outermost render_lock exited"

    def test_release_only_at_depth_zero(self, lock_path: Path) -> None:
        """Lock is released exactly when the outermost context manager exits.

        Why: Depth counter must correctly decrement so release happens at 0.
             Tests three nesting levels to ensure arithmetic is correct.
        What: Three nested render_lock() contexts. After each inner exit,
             asserts the lock is still held. After the outermost exit, asserts
             the lock is free.
        Test: held after depth-3 exit; held after depth-2 exit; free after
             depth-1 (outermost) exit.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)

        def _is_free() -> bool:
            fd = os.open(str(lock_path), os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
                return True
            except BlockingIOError:
                return False
            finally:
                os.close(fd)

        with render_lock(cfg):  # type: ignore[arg-type]  # depth 1
            with render_lock(cfg):  # type: ignore[arg-type]  # depth 2
                with render_lock(cfg):  # type: ignore[arg-type]  # depth 3
                    pass
                # depth back to 2 — still locked
                assert not _is_free(), "Lock released at depth 2 (should still be held)"
            # depth back to 1 — still locked
            assert not _is_free(), "Lock released at depth 1 (should still be held)"
        # depth back to 0 — now free
        assert _is_free(), "Lock not released after depth reached 0"

    def test_exception_in_inner_context_decrements_depth(self, lock_path: Path) -> None:
        """An exception inside the inner context properly decrements depth.

        Why: Exception safety: a raised exception inside a nested render_lock
             body must not leave the depth counter stuck at > 0, which would
             make all future acquires bypass the real flock forever.
        What: Enters outer then inner render_lock. Raises ValueError inside
             inner. Catches it at outer level. Asserts outer flock is still
             held (inner exit handled correctly). Exits outer. Asserts free.
        Test: lock held during outer after inner raises; lock free after outer.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)

        with render_lock(cfg):  # type: ignore[arg-type]
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    raise ValueError("inner body error")
            except ValueError:
                pass  # inner exited via exception — depth must have decremented

            # After the inner context exited (via exception), outer is still held.
            fd2 = os.open(str(lock_path), os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd2)

        # Outer exited normally — lock is free.
        fd3 = os.open(str(lock_path), os.O_RDWR)
        try:
            fcntl.flock(fd3, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd3, fcntl.LOCK_UN)
        finally:
            os.close(fd3)

    def test_exception_in_outer_context_resets_depth(self, lock_path: Path) -> None:
        """An exception in the outer context resets depth to 0.

        Why: If the outer finally block does not reset depth to 0, subsequent
             render_lock() calls in the same thread would skip the real flock
             (depth > 0 fast-path), leaving renders unserialized.
        What: Raises an exception inside the outermost render_lock body.
             Catches it. Then acquires render_lock again — asserts it succeeds
             and the lock file is updated (real flock was taken, not bypassed).
        Test: second render_lock() acquires normally; PID written to file.
        """
        from xgen.render_lock import _get_depth, render_lock

        cfg = _make_config(lock_path)

        try:
            with render_lock(cfg):  # type: ignore[arg-type]
                raise RuntimeError("outer body error")
        except RuntimeError:
            pass

        # Depth must be back to 0 — next acquire must do a real flock.
        assert _get_depth() == 0, f"depth stuck at {_get_depth()} after outer exception"

        # A fresh acquire must succeed and write PID to the file.
        with render_lock(cfg):  # type: ignore[arg-type]
            content = lock_path.read_text(encoding="utf-8")
            assert str(os.getpid()) in content, (
                "PID not written after post-exception re-acquire — depth was not reset properly"
            )

    def test_cross_process_exclusion_preserved_under_reentrancy(self, lock_path: Path) -> None:
        """While depth >= 1, another process still cannot get LOCK_EX|LOCK_NB.

        Why: The re-entrancy guard must not weaken cross-process mutual
             exclusion. A second independent fd (simulating another process)
             must still fail with BlockingIOError while we hold the lock,
             regardless of nesting depth.
        What: Enters outer then inner render_lock (depth == 2). Attempts a
             LOCK_NB acquire from a fresh fd (simulating another process).
             Asserts BlockingIOError.
        Test: BlockingIOError raised on fresh-fd attempt at nesting depth 2.
        """
        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        with render_lock(cfg):  # type: ignore[arg-type]
            with render_lock(cfg):  # type: ignore[arg-type]
                # At depth 2 — the OS flock must still be held.
                fd_other = os.open(str(lock_path), os.O_RDWR)
                try:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(fd_other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd_other)


# ---------------------------------------------------------------------------
# Cross-thread re-entrancy: thread B entering while thread A holds the lock
# must share the lock, never self-deadlock on the process's own LOCK_EX.
# ---------------------------------------------------------------------------


class TestCrossThreadReentrancy:
    """Thread B entering render_lock while thread A holds it must not deadlock.

    This is the regression for the cross-thread self-deadlock: with a
    threading.local() depth counter, thread B sees depth == 0, opens a fresh
    fd, and calls LOCK_EX — which blocks forever on the process's OWN existing
    flock. The process-wide depth counter lets thread B share thread A's lock.
    """

    def test_cross_thread_no_deadlock(self, lock_path: Path) -> None:
        """Thread B completes promptly while thread A holds the lock.

        Why: The critical cross-thread regression — thread B must NOT open a
             second fd and self-deadlock on the process's own LOCK_EX.
        What: Thread A acquires render_lock and signals via a_holds. Thread B
             waits for that signal, then enters render_lock and sets b_done.
             A spy wraps fcntl.flock to count LOCK_EX/LOCK_EX|LOCK_NB calls —
             there must be exactly ONE for the entire shared lock (only thread
             A's probe), proving thread B never called flock again.
        Test: b_done set within timeout (no deadlock); no exceptions; exactly
             one LOCK_EX-family flock call.
        """
        import unittest.mock as mock

        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        a_holds = threading.Event()
        b_done = threading.Event()
        errors: list[BaseException] = []
        flock_calls: list[tuple[int, int]] = []

        original_flock = fcntl.flock

        def spy_flock(fd: int, op: int) -> None:
            flock_calls.append((fd, op))
            original_flock(fd, op)

        def thread_a() -> None:
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    a_holds.set()
                    # Hold the lock until B finishes (bounded so we never hang).
                    b_done.wait(timeout=5.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                a_holds.set()

        def thread_b() -> None:
            a_holds.wait(timeout=5.0)
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    b_done.set()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                b_done.set()

        with mock.patch.object(fcntl, "flock", side_effect=spy_flock):
            ta = threading.Thread(target=thread_a, daemon=True)
            tb = threading.Thread(target=thread_b, daemon=True)
            ta.start()
            tb.start()
            tb.join(timeout=3.0)
            ta.join(timeout=3.0)

        assert not errors, f"Thread raised: {errors!r}"
        assert b_done.is_set(), (
            "Thread B did not complete within timeout — cross-thread self-deadlock regression!"
        )
        # Only thread A's acquire should have called flock to take the lock;
        # thread B must share it without any LOCK_EX-family call of its own.
        ex_calls = [
            op for _, op in flock_calls if op in (fcntl.LOCK_EX, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ]
        assert len(ex_calls) == 1, (
            f"Expected exactly one LOCK_EX-family flock call (thread A only); got {flock_calls!r}"
        )


# ---------------------------------------------------------------------------
# Sentinel reset on setup failure (regression for BLOCK-severity defect)
# ---------------------------------------------------------------------------


class TestSentinelResetOnSetupFailure:
    """Sentinel (-1) is reset and waiters notified when setup raises.

    Before the fix, mkdir and os.open were placed OUTSIDE the try/except
    block. A failure there left _proc_depth == -1 permanently, hanging every
    thread blocked in wait_for(lambda: _proc_depth != -1). The fix moves both
    operations inside the try so the except BaseException handler always runs.
    """

    def test_osopen_failure_resets_sentinel_and_unblocks_waiter(
        self, lock_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """os.open raising inside the owner try-block resets the sentinel and unblocks waiters.

        Why: Regression — before the fix, os.open outside the try left
             _proc_depth == -1 forever, permanently hanging all threads waiting
             in wait_for(lambda: _proc_depth != -1). The except handler that
             resets the sentinel was never reached.
        What: Patches os.open (first call only) to raise OSError. Thread A
             calls render_lock() sequentially; it must raise OSError. Thread B
             calls render_lock() after A finishes; it must acquire within 2 s,
             proving the sentinel was reset and notify_all() was called.
        Test: a_exception[0] is OSError; acquired_event set within join timeout.
        """
        import xgen.render_lock as rl_module
        from xgen.render_lock import render_lock

        original_open = rl_module.os.open
        call_count = 0

        def failing_then_real_open(path: str, flags: int, mode: int = 0o666) -> int:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise OSError(13, "simulated PermissionError on os.open")
            return original_open(path, flags, mode)

        monkeypatch.setattr(rl_module.os, "open", failing_then_real_open)

        cfg = _make_config(lock_path)
        a_raised = threading.Event()
        a_exception: list[BaseException] = []
        acquired_event = threading.Event()
        b_exception: list[BaseException] = []

        def thread_a() -> None:
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    pass
            except OSError as exc:
                a_exception.append(exc)
            finally:
                a_raised.set()

        def thread_b() -> None:
            # Wait for thread A to fail so we know the sentinel was reset.
            a_raised.wait(timeout=5.0)
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    acquired_event.set()
            except BaseException as exc:  # noqa: BLE001
                b_exception.append(exc)
                acquired_event.set()

        ta = threading.Thread(target=thread_a, daemon=True)
        tb = threading.Thread(target=thread_b, daemon=True)
        ta.start()
        tb.start()
        ta.join(timeout=3.0)
        tb.join(timeout=3.0)

        assert not ta.is_alive(), "Thread A did not complete"
        assert not tb.is_alive(), (
            "Thread B did not complete within timeout — "
            "sentinel was not reset after os.open failure (waiter deadlock regression)"
        )
        assert len(a_exception) == 1 and isinstance(a_exception[0], OSError), (
            f"Thread A should have raised OSError; got: {a_exception}"
        )
        assert acquired_event.is_set(), "Thread B never acquired the lock after A's os.open failure"
        assert not b_exception, f"Thread B raised unexpectedly: {b_exception}"

    def test_mkdir_failure_resets_sentinel_and_unblocks_waiter(
        self, lock_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """mkdir raising inside the owner try-block resets the sentinel and unblocks waiters.

        Why: Same root defect as os.open — mkdir was also outside the try. A
             PermissionError on the lock directory would have left the sentinel
             stuck at -1, hanging all waiters permanently.
        What: Patches Path.mkdir (first call only) to raise PermissionError.
             Thread A calls render_lock(); must raise PermissionError. Thread B
             calls render_lock() after A finishes; must acquire within 2 s.
        Test: a_exception[0] is PermissionError; acquired_event set within timeout.
        """
        import xgen.render_lock as rl_module
        from xgen.render_lock import render_lock

        original_mkdir = Path.mkdir
        mkdir_call_count = 0

        def failing_then_real_mkdir(
            self: Path,
            *,
            mode: int = 0o777,
            parents: bool = False,
            exist_ok: bool = False,
        ) -> None:
            nonlocal mkdir_call_count
            mkdir_call_count += 1
            if mkdir_call_count == 1:
                raise PermissionError(13, "simulated PermissionError on mkdir")
            original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

        monkeypatch.setattr(Path, "mkdir", failing_then_real_mkdir)
        # Ensure os.open is untouched so the second acquire works.
        _ = rl_module  # confirm module is loaded

        cfg = _make_config(lock_path)
        a_raised = threading.Event()
        a_exception: list[BaseException] = []
        acquired_event = threading.Event()
        b_exception: list[BaseException] = []

        def thread_a() -> None:
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    pass
            except PermissionError as exc:
                a_exception.append(exc)
            finally:
                a_raised.set()

        def thread_b() -> None:
            a_raised.wait(timeout=5.0)
            try:
                with render_lock(cfg):  # type: ignore[arg-type]
                    acquired_event.set()
            except BaseException as exc:  # noqa: BLE001
                b_exception.append(exc)
                acquired_event.set()

        ta = threading.Thread(target=thread_a, daemon=True)
        tb = threading.Thread(target=thread_b, daemon=True)
        ta.start()
        tb.start()
        ta.join(timeout=3.0)
        tb.join(timeout=3.0)

        assert not ta.is_alive(), "Thread A did not complete"
        assert not tb.is_alive(), (
            "Thread B did not complete within timeout — "
            "sentinel was not reset after mkdir failure (waiter deadlock regression)"
        )
        assert len(a_exception) == 1 and isinstance(a_exception[0], PermissionError), (
            f"Thread A should have raised PermissionError; got: {a_exception}"
        )
        assert acquired_event.is_set(), "Thread B never acquired the lock after A's mkdir failure"
        assert not b_exception, f"Thread B raised unexpectedly: {b_exception}"


# ---------------------------------------------------------------------------
# MLX cache clear on outermost release only
# ---------------------------------------------------------------------------


class TestCacheClearOnOutermostRelease:
    """_mlx_shim.clear_cache() runs exactly once, on the outermost release.

    Why: A long-lived process (xgen serve, or any process holding the lock
         across a batch) must shrink MLX's memory pool as soon as it drops
         the render lock for good — but NOT on every nested/re-entrant exit,
         which would defeat the warm-cache benefit a batch relies on while
         the lock is still held across its whole loop.
    """

    def test_clear_cache_called_once_on_single_acquire(
        self, lock_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A single (non-nested) render_lock() clears the cache exactly once.

        Why: Baseline — the common case (one CLI render) must evict promptly.
        What: Mocks xgen._mlx_shim.clear_cache; enters/exits render_lock once;
             asserts the mock was called exactly once, after exit.
        Test: call_count == 0 during the body, == 1 after exit.
        """
        from unittest.mock import MagicMock, patch

        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        mock_shim = MagicMock()
        with patch("xgen.render_lock._mlx_shim", mock_shim):
            with render_lock(cfg):  # type: ignore[arg-type]
                assert mock_shim.clear_cache.call_count == 0, "cache cleared before release"
            assert mock_shim.clear_cache.call_count == 1, (
                "expected exactly one clear_cache() call on release, got "
                f"{mock_shim.clear_cache.call_count}"
            )

    def test_clear_cache_not_called_on_nested_release(
        self, lock_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nested render_lock() exits do NOT clear the cache; only the outermost does.

        Why: A batch/project run holds the lock across its whole loop via an
             outer render_lock(); each per-item render_lock() call inside must
             be a re-entrant no-op that preserves the warm model cache. Only
             when the outer context finally exits should eviction fire.
        What: Mocks clear_cache; enters outer, then inner render_lock; exits
             inner; asserts clear_cache still NOT called; exits outer; asserts
             called exactly once total.
        Test: call_count == 0 after inner exit (outer still held); == 1 after
             outer exit.
        """
        from unittest.mock import MagicMock, patch

        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        mock_shim = MagicMock()
        with patch("xgen.render_lock._mlx_shim", mock_shim):
            with render_lock(cfg):  # type: ignore[arg-type]
                with render_lock(cfg):  # type: ignore[arg-type]
                    pass
                assert mock_shim.clear_cache.call_count == 0, (
                    "clear_cache() fired on a nested (non-outermost) release"
                )
            assert mock_shim.clear_cache.call_count == 1, (
                "expected exactly one clear_cache() call after outermost release, "
                f"got {mock_shim.clear_cache.call_count}"
            )

    def test_clear_cache_runs_even_if_body_raised(
        self, lock_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """clear_cache() still fires when the wrapped render body raises.

        Why: A failed render must not leak a resident model — eviction is a
             cleanup step and must run via the finally path regardless of
             success or failure of the caller's work.
        What: Mocks clear_cache; enters render_lock and raises inside the body;
             catches the exception; asserts clear_cache was still called once.
        Test: call_count == 1 after the exception propagates and is caught.
        """
        from unittest.mock import MagicMock, patch

        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        mock_shim = MagicMock()
        with patch("xgen.render_lock._mlx_shim", mock_shim):
            with pytest.raises(ValueError):
                with render_lock(cfg):  # type: ignore[arg-type]
                    raise ValueError("simulated render failure")
            assert mock_shim.clear_cache.call_count == 1, (
                "clear_cache() did not run after the wrapped body raised"
            )

    def test_clear_cache_not_called_when_lock_disabled(
        self, lock_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """render_lock_enabled=False never touches the MLX cache.

        Why: The disable escape hatch must remain a complete no-op — it must
             not gain a side effect of clearing the cache, since callers using
             it are opting entirely out of lock-related behaviour.
        What: Mocks clear_cache; enters/exits a disabled render_lock; asserts
             clear_cache was never called.
        Test: call_count == 0.
        """
        from unittest.mock import MagicMock, patch

        from xgen.render_lock import render_lock

        disabled_cfg = _make_config(lock_path, enabled=False)
        mock_shim = MagicMock()
        with patch("xgen.render_lock._mlx_shim", mock_shim):
            with render_lock(disabled_cfg):  # type: ignore[arg-type]
                pass
            assert mock_shim.clear_cache.call_count == 0, (
                "clear_cache() was called despite render_lock_enabled=False"
            )

    def test_clear_cache_exception_does_not_mask_render_result(
        self, lock_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A raising clear_cache() must not propagate or mask the render outcome.

        Why: Eviction is best-effort cleanup; if the MLX shim itself somehow
             raises, that must never surface to the caller (masking a real
             render error, or turning a successful render into a crash).
        What: Mocks clear_cache to raise RuntimeError; runs a normal (non-
             raising) render_lock body; asserts no exception escapes.
        Test: No exception raised out of the `with render_lock(...)` block.
        """
        from unittest.mock import MagicMock, patch

        from xgen.render_lock import render_lock

        cfg = _make_config(lock_path)
        mock_shim = MagicMock()
        mock_shim.clear_cache.side_effect = RuntimeError("shim exploded")
        with patch("xgen.render_lock._mlx_shim", mock_shim):
            with render_lock(cfg):  # type: ignore[arg-type]
                pass  # must not raise on exit despite clear_cache raising
