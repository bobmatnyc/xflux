"""Machine-global single-instance render lock via fcntl.flock.

Why: MLX loads ~25 GB model weights into unified memory per process. Two
     concurrent xgen renders would double the GPU memory footprint and cause
     OOM. This module provides a cross-process advisory lock that blocks a
     second invocation at startup — BEFORE any model loads — and queues it
     until the first render finishes. The lock must be acquired early and held
     for the entire command so the queued process never loads its model while
     the first is resident.
What: render_lock(config) is a contextlib.contextmanager that acquires an
     exclusive fcntl flock on ~/.xgen/render.lock (or XGEN_RENDER_LOCK_PATH).
     If the lock is held by another process, a friendly "waiting…" message is
     printed to stderr (showing the holder's PID and start time), then a
     blocking flock is called to queue. On acquire, the current PID, ISO
     timestamp, and argv are written to the lock file so future waiters can
     report who holds it. The kernel auto-releases the flock on process death
     (crash or SIGKILL), so stale locks are impossible. Set
     XGEN_RENDER_LOCK_ENABLED=false to bypass the lock (safety valve; default
     is enabled). On the outermost release, clear_cache() drops OS-visible RSS
     from ~30-37 GB peak to a ~4.5 GB floor within seconds; that floor is a
     GPU-driver (Metal/"IOAccelerator") residual that persists until process
     exit — expected, not a leak. See the clear_cache() call below for detail.

     Re-entrancy (process-wide): a nested or concurrent render_lock() call in
     the SAME process (any thread) is a safe no-op — the existing outer flock
     is kept and no second fd or flock call is made. This is correct because
     flock is per-open-file-description; a new LOCK_EX on a second fd in the
     same process would block on the process's own existing lock (self-deadlock).
     A process-wide integer depth counter (not threading.local) ensures all
     threads share the same re-entrancy view.

     Non-blocking acquire (blocking=False): render_lock(config, blocking=False)
     attempts the OS flock with LOCK_NB instead of the unbounded blocking
     LOCK_EX. When the lock is held by another process, it raises
     RenderLockBusy immediately instead of parking the calling thread in
     flock() forever — critical for callers (e.g. xgen.warm_manager's worker
     thread) that must never block on cross-process contention. The
     non-blocking path shares the EXACT SAME process-wide depth counter and
     _proc_lock_fd as the blocking path: a re-entrant call (depth > 0, this
     process already holds the OS lock) always succeeds regardless of
     `blocking`, since no new OS-level flock is ever attempted in that case.
     Only the depth == 0 case (this process does not yet hold the OS lock)
     differs by `blocking`. When another thread in this process is mid-
     acquisition (the -1 sentinel), the non-blocking path treats that as busy
     too — rather than waiting on the sentinel to clear (which could itself
     block indefinitely if that thread's own acquisition is blocked on
     cross-process contention) — so render_lock(blocking=False) NEVER blocks
     the calling thread, by construction.
Test: See tests/test_render_lock.py — mutual exclusion (two fds, LOCK_NB),
     PID written to file after acquire, cross-process queue timing (real
     subprocess), disable escape hatch, kernel auto-release on SIGKILL,
     re-entrancy (nested acquire completes promptly, outer flock preserved),
     cross-thread re-entrancy (thread B enters while thread A holds the lock
     and must not deadlock), sentinel reset on setup failure (os.open /
     mkdir raises → depth reset to 0 and waiters unblocked), non-blocking
     acquire (RenderLockBusy raised promptly when externally held, succeeds
     when free, and re-enters successfully when this process already holds
     the lock).
"""

from __future__ import annotations

import fcntl
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from xgen._mlx_shim import shim as _mlx_shim

if TYPE_CHECKING:
    from xgen.config import AppConfig

# ---------------------------------------------------------------------------
# Process-wide re-entrancy state.
# ---------------------------------------------------------------------------
# Why: flock is per-open-file-description (not per-process). If the same
#      process opens a second fd and calls LOCK_EX it blocks on its own
#      existing LOCK_EX — permanent self-deadlock. We must track depth at
#      PROCESS level (not per-thread) so that any thread entering render_lock
#      while another thread already holds it takes the fast-path no-op instead
#      of opening a fresh fd that would self-deadlock.
# What: _proc_depth is a plain int (process-wide), guarded by _proc_condition
#      (a threading.Condition). The sentinel value -1 means "OS-lock
#      acquisition in progress" so concurrent threads wait for the winner to
#      finish rather than each opening a fresh fd. _proc_lock_fd holds the fd
#      of the OS lock while held (-1 when free). Only the thread that finds
#      depth == 0 first does os.open + fcntl.flock; concurrent threads wait on
#      the Condition until depth >= 1 (the OS lock is confirmed held), then
#      no-op and share. Whichever thread decrements depth to 0 releases the OS
#      lock — it reads the shared fd from _proc_lock_fd, so it need not be the
#      original owner thread.
# Test: assert nested render_lock() in same thread does NOT call flock a
#      second time; assert a second thread entering while the first holds the
#      lock completes promptly (no deadlock) and does NOT call flock again.

_proc_depth: int = 0
_proc_lock_fd: int = -1
_proc_condition: threading.Condition = threading.Condition(threading.Lock())


class RenderLockBusy(Exception):
    """Raised by render_lock(config, blocking=False) when the lock is unavailable.

    Why: Callers that must never block the calling thread (e.g.
         xgen.warm_manager's worker-thread-only warm hold — see its module
         docstring) need a way to attempt the render lock and immediately
         learn "not right now" instead of parking in fcntl.flock(LOCK_EX)
         indefinitely. Raising a dedicated exception (rather than returning a
         sentinel) lets the normal `with render_lock(...)` shape stay
         identical between the blocking and non-blocking call forms — only
         the handling of this one exception differs.
    What: Raised either when the OS-level flock is held by another process
          (LOCK_NB probe raised BlockingIOError) or when another thread in
          THIS process is currently mid-acquisition (the -1 sentinel — see
          render_lock's module docstring) and blocking on the sentinel to
          clear would itself risk an unbounded wait.
    Test: See tests/test_render_lock.py's TestNonBlockingAcquire — raised
         when a second fd holds LOCK_EX; NOT raised (re-entrant success) when
         this process already holds the lock at depth > 0.
    """


def _get_depth() -> int:
    """Return the current process-wide lock nesting depth.

    Why: Single read point makes tests and internal callers consistent.
    What: Returns _proc_depth under the condition mutex.
    Test: In a fresh process, returns 0. After acquire, returns 1.
    """
    with _proc_condition:
        return _proc_depth


# ---------------------------------------------------------------------------
# Internal helpers (also used / tested directly)
# ---------------------------------------------------------------------------


def _read_holder_info(fd: int) -> tuple[str, str]:
    """Read PID and Started fields from the lock file via the open fd.

    Why: Consolidates the holder-info read so it can be tested independently
         from the flock machinery.
    What: Seeks to start of fd, reads up to 512 bytes, decodes as UTF-8 (with
         error replacement), and parses 'PID: <value>' and 'Started: <value>'
         lines. Returns ('', '') when the file is empty or unreadable.
    Test: Write known content to a tmp file; open it; pass the fd to this
         function; assert PID and Started are returned correctly.
    """
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 512)
        content = raw.decode("utf-8", errors="replace")
    except OSError:
        return "", ""

    pid_str = ""
    started_str = ""
    for line in content.splitlines():
        if line.startswith("PID:"):
            pid_str = line.split(":", 1)[1].strip()
        elif line.startswith("Started:"):
            started_str = line.split(":", 1)[1].strip()
    return pid_str, started_str


def _write_holder_info(fd: int) -> None:
    """Truncate the lock file and write current PID, timestamp, and argv.

    Why: Gives future waiters enough context (PID, time) to display a helpful
         'waiting on PID X started at T' message without polling /proc.
    What: Truncates fd to zero, seeks to start, writes 'PID: <pid>\\n
         Started: <iso-ts>\\nCommand: <argv>\\n', then fsyncs so the content
         is visible to other processes before they read it.
    Test: Call on a freshly opened tmp file fd; read the file; assert it
         contains str(os.getpid()) and an ISO timestamp.
    """
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    started = datetime.now(UTC).replace(microsecond=0).isoformat()
    argv_str = " ".join(sys.argv)
    info = f"PID: {os.getpid()}\nStarted: {started}\nCommand: {argv_str}\n"
    os.write(fd, info.encode("utf-8"))
    os.fsync(fd)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@contextmanager
def render_lock(
    config: AppConfig,
    on_wait: Callable[[], None] | None = None,
    *,
    blocking: bool = True,
) -> Iterator[None]:
    """Acquire the machine-global exclusive render lock before yielding.

    Why: Prevents two xgen processes from each loading a ~25 GB model into
         unified GPU memory simultaneously (total ~50 GB → OOM). The lock
         MUST be acquired before the generator/model loads so the queued
         process blocks at startup, not mid-generation.

         Re-entrancy safety (process-wide): any nested or concurrent call
         within the SAME process (same thread OR a different thread) is a
         no-op that shares the single outer flock. Without this guard,
         cli.run (which holds the lock for a whole batch file) calling
         cli.image / cli.video (which also acquire the lock) would self-
         deadlock, and a second thread entering render_lock while the first
         holds it would open a new fd and block on the process's own LOCK_EX.

    What: on_wait, when given, is called (with no arguments, best-effort —
         any exception it raises is swallowed) exactly once, immediately
         BEFORE the blocking LOCK_EX call, only when the non-blocking probe
         actually detects contention (a second waiter never fires it for a
         lock it acquired uncontended). This is the one observation point a
         caller (e.g. the develop pipeline's debug logger) can use to record
         "this run waited on another render" without polling or scraping
         stderr. Ignored when blocking=False (there is no blocking LOCK_EX
         call to precede in that mode). No-ops immediately if
         config.render_lock_enabled is False. blocking (keyword-only,
         default True) selects between the original unbounded-wait behaviour
         (preserved unchanged for every existing caller) and a non-blocking
         attempt that raises RenderLockBusy instead of parking the thread —
         see RenderLockBusy's docstring and the module docstring's
         "Non-blocking acquire" section. Uses a process-wide depth counter
         guarded by a threading.Condition:
         - depth == 0: this call wins ownership, sets the -1 sentinel, opens
           the lock file and takes the OS flock (non-blocking probe, then —
           when blocking=True — a friendly stderr message + blocking LOCK_EX
           if held by another process; when blocking=False, a BlockingIOError
           on the probe instead raises RenderLockBusy without ever calling
           the blocking LOCK_EX). On acquire it sets depth=1, stores the fd,
           and notifies waiters.
         - depth == -1 (another thread is acquiring): when blocking=True,
           waits on the Condition until the sentinel clears, then
           re-evaluates. When blocking=False, immediately raises
           RenderLockBusy instead of waiting on the sentinel (that thread's
           own acquisition may itself be blocked on cross-process
           contention, so waiting here could be unbounded too).
         - depth > 0: re-entrant — increments depth and shares the OS lock
           (this branch is identical for both blocking values: a process
           that already holds the OS lock never needs to attempt a new one).
         On exit every caller decrements depth; whichever caller brings depth
         to 0 performs LOCK_UN + close on the shared fd (it need not be the
         original owner thread), then calls _mlx_shim.clear_cache() to shrink
         MLX's memory pool — enforcing "at most one process holds a rendering
         model resident at a time" even for a long-lived `xgen serve` that
         only rendered once. Re-entrant (nested) exits that don't bring depth
         to 0 do NOT clear the cache, so a batch/project run holding the lock
         across many renders keeps its warm model until the whole batch's
         lock releases. The kernel auto-releases the flock on crash/SIGKILL.
    Test: Enter the context manager and assert a second LOCK_NB attempt on a
         fresh fd raises BlockingIOError. Assert the lock file contains the
         current PID. Nested render_lock() must complete without blocking and
         must not call fcntl.flock a second time. A second thread entering
         while the first holds the lock must also complete promptly (no
         deadlock). Assert _mlx_shim.clear_cache() is called exactly once on
         outermost exit and NOT on nested exits, and that it still runs if the
         wrapped body raised. See tests/test_render_lock.py.
    """
    global _proc_depth, _proc_lock_fd

    if not config.render_lock_enabled:
        yield
        return

    # Decide our role under the condition mutex.
    i_am_owner = False
    with _proc_condition:
        if blocking:
            # Wait until no acquisition is in progress (sentinel -1 cleared).
            _proc_condition.wait_for(lambda: _proc_depth != -1)
        elif _proc_depth == -1:
            # Non-blocking: another thread is mid-acquisition. Waiting for
            # the sentinel to clear could itself block indefinitely (that
            # thread may be parked in a blocking cross-process LOCK_EX), so
            # treat this as busy rather than waiting.
            raise RenderLockBusy(
                "render_lock(blocking=False): another thread in this process "
                "is currently acquiring the lock"
            )
        if _proc_depth == 0:
            # First acquirer in this process — take ownership of the OS lock.
            _proc_depth = -1  # sentinel: OS-lock acquisition in progress
            i_am_owner = True
        else:
            # Re-entrant (depth > 0): another call already holds the OS lock.
            _proc_depth += 1

    if i_am_owner:
        lock_path: Path = config.render_lock_path
        fd: int = -1  # initialise before try so the except guard can check it
        try:
            # Both mkdir and os.open are INSIDE the try so any failure (e.g.
            # PermissionError, ENOSPC) is caught by the except BaseException
            # handler below, which resets the sentinel and notifies waiters.
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
            # Non-blocking probe to detect cross-process contention.
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not blocking:
                    # Non-blocking caller: never wait. Raising here is caught
                    # by the except BaseException handler below, which resets
                    # the sentinel, closes fd, and re-raises — reusing the
                    # exact same cleanup path as any other setup failure.
                    raise RenderLockBusy(
                        "render_lock(blocking=False): lock is held by another process"
                    ) from None
                pid_str, started_str = _read_holder_info(fd)
                parts: list[str] = ["Another xgen render is in progress"]
                if pid_str:
                    detail = f"PID {pid_str}"
                    if started_str:
                        detail += f", started {started_str}"
                    parts.append(f"({detail})")
                parts.append("; waiting for it to finish…")
                print(" ".join(parts), file=sys.stderr, flush=True)
                if on_wait is not None:
                    try:
                        on_wait()
                    except Exception:  # noqa: BLE001 - observer must never break the lock
                        pass
                # Block until the holder releases — always queue, never abort.
                fcntl.flock(fd, fcntl.LOCK_EX)

            # OS lock acquired — stamp our identity for future waiters.
            _write_holder_info(fd)

            # Publish: depth=1 and the shared fd; wake any waiting threads.
            with _proc_condition:
                _proc_lock_fd = fd
                _proc_depth = 1
                _proc_condition.notify_all()
        except BaseException:
            # Acquisition failed (mkdir, os.open, or flock raised) before we
            # published depth=1: reset the sentinel so waiters can retry,
            # then close any open fd and re-raise.
            with _proc_condition:
                _proc_depth = 0
                _proc_lock_fd = -1
                _proc_condition.notify_all()
            if fd != -1:
                os.close(fd)
            raise

    # At this point depth >= 1 and the OS lock is held (by this process).
    try:
        yield
    finally:
        release_fd: int = -1
        with _proc_condition:
            _proc_depth -= 1
            if _proc_depth == 0:
                # We are the last user — release the shared OS lock.
                release_fd = _proc_lock_fd
                _proc_lock_fd = -1
            _proc_condition.notify_all()
        if release_fd != -1:
            try:
                fcntl.flock(release_fd, fcntl.LOCK_UN)
            finally:
                os.close(release_fd)
                # Outermost release only (release_fd is set exactly when this
                # caller brought depth to 0): shrink MLX's memory pool now,
                # rather than letting the model stay resident for the rest of
                # this process's life (critical for a long-lived `xgen serve`
                # that rendered once, and for any CLI process going idle).
                # Runs unconditionally in this nested finally so it fires even
                # if LOCK_UN raised, and never masks that (or a render) error
                # by swallowing whatever _mlx_shim.clear_cache() raises — the
                # shim itself already no-ops when MLX is unavailable.
                # Note: clear_cache() frees MLX-tracked buffers (model weights
                # included), dropping OS-visible RSS from ~30-37 GB peak down
                # to a ~4.5 GB floor within seconds. That floor is a GPU-driver
                # residual (Metal/"IOAccelerator" allocations) that clear_cache()
                # does NOT and cannot reclaim — it is released only when the
                # process exits. This is expected steady-state behaviour for
                # any process that has rendered at least once, not a leak.
                try:
                    _mlx_shim.clear_cache()
                except Exception:  # noqa: BLE001 - eviction must never fail the caller
                    pass
