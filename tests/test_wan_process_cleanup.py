"""Offline tests for guaranteed Wan subprocess-group cleanup on all exit paths.

All model/subprocess behavior is OFFLINE — no model downloads, no real Wan /
mlx-video. A handful of tests spawn a real, lightweight dummy subprocess
(`python -c "import time; time.sleep(N)"`) purely to exercise process-group
kill semantics (SIGTERM/SIGKILL, killpg) without any external dependency.

Coverage:
  T1. _terminate_process_group() kills a real running process group, escalating
      to SIGKILL if the child ignores SIGTERM, and is a no-op on an already-
      exited process.
  T2. WanVideoGenerator.generate() registers the Popen with the memory_guard
      child registry before the poll loop and unregisters it afterward,
      regardless of outcome.
  T3. An exception raised mid-poll-loop (e.g. KeyboardInterrupt) still tears
      down the subprocess via the finally block; a process the poll loop
      already reaped itself (clean exit / RSS kill) is not touched again by
      the finally safety net.
"""

from __future__ import annotations

import hashlib
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xgen.config import AppConfig
from xgen.generators.video import _terminate_process_group
from xgen.models import GenerationRequest

_GB = 1024**3


def _make_req(tmp_path: Path, **kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest rooted at tmp_path."""
    defaults: dict[str, Any] = {
        "prompt": "a snowy mountain at dawn",
        "output_dir": tmp_path,
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _make_wan_gen(
    tmp_path: Path,
    *,
    rss_sampler: Any = None,
    poll_sleep: Any = None,
    config: AppConfig | None = None,
) -> Any:
    """Create a WanVideoGenerator with test-safe injectable defaults."""
    from xgen.generators.video import WanVideoGenerator

    return WanVideoGenerator(
        model_dir="/fake/model",
        wan_python="/nonexistent",
        config=config,
        _rss_sampler=rss_sampler,
        _poll_sleep=poll_sleep if poll_sleep is not None else (lambda _: None),
        _now_tag_fn=lambda: "TAG",
    )


def _spawn_sleeper(seconds: float = 30.0) -> subprocess.Popen[bytes]:
    """Spawn a real, short-lived dummy subprocess in its own session."""
    return subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({seconds})"],
        start_new_session=True,
    )


# ---------------------------------------------------------------------------
# T1. _terminate_process_group real-subprocess behavior
# ---------------------------------------------------------------------------


class TestTerminateProcessGroup:
    """_terminate_process_group() guarantees a running process group dies."""

    def test_kills_running_process_group(self) -> None:
        """A real, running dummy subprocess is dead after the call returns.

        Why: This is the core safety net Fix 1 provides — proof it can
             actually terminate a live child, not just call mocked APIs.
        What: Spawn a 30 s sleeper; call _terminate_process_group(); assert
              poll() is no longer None.
        Test: proc.poll() is not None after the call.
        """
        proc = _spawn_sleeper()
        try:
            assert proc.poll() is None, "Precondition: process should be running"
            _terminate_process_group(proc, grace_period=2.0)
            assert proc.poll() is not None, "Process must be dead after teardown"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_noop_when_already_exited(self) -> None:
        """Calling on an already-exited process does not raise.

        Why: The finally block always calls this; it must be safe to call on
             a process that the poll loop already reaped.
        What: Spawn and wait for a trivial subprocess to exit; call the
              teardown helper; assert no exception is raised.
        Test: No exception propagates.
        """
        proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        proc.wait()
        assert proc.poll() is not None
        _terminate_process_group(proc, grace_period=1.0)  # must not raise

    def test_escalates_to_sigkill_when_sigterm_ignored(self) -> None:
        """A child that ignores SIGTERM is still killed via SIGKILL escalation.

        Why: Verifies the grace-period-then-SIGKILL escalation path, not just
             the happy-path SIGTERM-is-enough case.
        What: Spawn a child that installs SIG_IGN for SIGTERM then sleeps;
              call the teardown helper with a short grace period; assert the
              process is dead (only possible via the SIGKILL escalation).
        Test: proc.poll() is not None after the call.
        """
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "time.sleep(30)",
            ],
            start_new_session=True,
        )
        try:
            assert proc.poll() is None
            _terminate_process_group(proc, grace_period=1.0)
            assert proc.poll() is not None, "SIGKILL escalation must still kill the process"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


# ---------------------------------------------------------------------------
# T2. Child-registry wiring in generate()
# ---------------------------------------------------------------------------


class TestChildRegistryWiring:
    """generate() registers the Popen before polling and always unregisters it."""

    def test_register_and_unregister_called_around_clean_exit(self, tmp_path: Path) -> None:
        """register_child/unregister_child are each called once around a clean run.

        Why: Confirms Fix 3's wiring — the memory_guard watchdog can only find
             the Wan child if generate() actually registers it.
        What: Mock Popen to a clean-exit process; spy on register_child /
              unregister_child; assert each called exactly once with proc.
        Test: mock_register.assert_called_once_with(proc);
              mock_unregister.assert_called_once_with(proc).
        """
        prompt = "a snowy mountain at dawn"
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        expected_path = tmp_path / f"wan_{prompt_hash}_TAG.mp4"
        expected_path.touch()

        proc = MagicMock()
        proc.pid = 12345
        proc.poll.return_value = 0
        proc.wait.return_value = 0

        with (
            patch("subprocess.Popen", return_value=proc),
            patch("xgen.generators.video.register_child") as mock_register,
            patch("xgen.generators.video.unregister_child") as mock_unregister,
        ):
            gen = _make_wan_gen(tmp_path, rss_sampler=lambda pid: int(1 * _GB))
            req = _make_req(tmp_path, prompt=prompt)
            gen.generate(req)

        mock_register.assert_called_once_with(proc)
        mock_unregister.assert_called_once_with(proc)


# ---------------------------------------------------------------------------
# T3. finally-block safety net for interrupt/exception paths
# ---------------------------------------------------------------------------


class TestFinallySafetyNet:
    """The finally block cleans up on interrupt paths without double-killing."""

    def test_keyboard_interrupt_during_sleep_triggers_finally_cleanup(self, tmp_path: Path) -> None:
        """A KeyboardInterrupt raised between polls still kills the process group.

        Why: This is the exact orphaning scenario from the bug report — Ctrl-C
             (or any exception) during the poll loop must not leave the Wan
             child running.
        What: Inject a _poll_sleep that raises KeyboardInterrupt; proc.poll()
              always returns None (never exits on its own); assert
              KeyboardInterrupt propagates AND os.killpg was called with
              SIGTERM (the finally-block's first escalation step).
        Test: pytest.raises(KeyboardInterrupt); mock_killpg called once with
              SIGTERM.
        """
        proc = MagicMock()
        proc.pid = 12345
        proc.poll.return_value = None  # never exits on its own
        proc.wait.return_value = 0

        def raising_sleep(_: float) -> None:
            raise KeyboardInterrupt

        with (
            patch("subprocess.Popen", return_value=proc),
            patch("os.killpg") as mock_killpg,
            patch("os.getpgid", return_value=9999),
        ):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(1 * _GB),  # comfortably under any limit
                poll_sleep=raising_sleep,
            )
            req = _make_req(tmp_path)

            with pytest.raises(KeyboardInterrupt):
                gen.generate(req)

        mock_killpg.assert_called_once_with(9999, signal.SIGTERM)

    def test_rss_kill_branch_is_not_double_killed_by_finally(self, tmp_path: Path) -> None:
        """A process already killed by the RSS-exceeded branch is not re-killed.

        Why: The finally block must be a no-op when the poll loop's own
             RSS-kill branch already reaped the process — otherwise every
             OOM abort would call killpg twice.
        What: Inject an over-limit RSS sampler so the existing RSS-kill branch
              fires (SIGKILL); proc.poll() flips to non-None (killed) after
              the branch calls proc.wait(); assert killpg is called exactly
              ONCE (by the RSS branch, not again by the finally).
        Test: mock_killpg.call_count == 1.
        """
        proc = MagicMock()
        proc.pid = 12345
        # First poll(): still running -> RSS branch fires and "kills" it.
        # All subsequent poll() calls (including any from the finally,
        # if the guard failed to prevent it) report the process as dead.
        proc.poll.side_effect = [None] + [-9] * 10
        proc.wait.return_value = -9

        with (
            patch("subprocess.Popen", return_value=proc),
            patch("os.killpg") as mock_killpg,
            patch("os.getpgid", return_value=9999),
        ):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(200 * _GB),
                config=AppConfig.model_construct(max_rss_gb=10.0),
            )
            req = _make_req(tmp_path)

            with pytest.raises(RuntimeError, match="Wan render aborted"):
                gen.generate(req)

        mock_killpg.assert_called_once_with(9999, signal.SIGKILL)
