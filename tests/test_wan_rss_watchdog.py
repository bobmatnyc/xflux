"""Offline tests for the Wan subprocess RSS watchdog.

All tests are OFFLINE — no model downloads, no real subprocess, no network.
Popen is mocked; psutil.virtual_memory is mocked where needed.

Coverage:
  R1. Monitor kills the process group when sampled RSS exceeds the limit.
  R2. killpg is called with SIGKILL when RSS exceeds limit.
  R3. RuntimeError is raised with the correct message when RSS is exceeded.
  R4. Monitor does NOT kill when RSS stays under the limit and the process exits 0.
  R5. Default RSS limit = int(0.85 * psutil.virtual_memory().total) when no config.
  R6. Config max_rss_gb overrides the default limit.
  R7. Non-zero subprocess exit raises RuntimeError (exit code in message).
  R8. Falls back to proc.kill() when os.killpg raises OSError.
"""

from __future__ import annotations

import hashlib
import signal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xgen.config import AppConfig
from xgen.models import GenerationRequest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GB = 1024**3


def _make_req(tmp_path: Path, **kwargs: Any) -> GenerationRequest:
    """Return a minimal GenerationRequest rooted at tmp_path."""
    defaults: dict[str, Any] = {
        "prompt": "a snowy mountain at dawn",
        "output_dir": tmp_path,
    }
    defaults.update(kwargs)
    return GenerationRequest(**defaults)


def _expected_output_path(tmp_path: Path, prompt: str = "a snowy mountain at dawn") -> Path:
    """Compute the deterministic output path that generate() will produce.

    Why: generate() derives the filename from sha256(prompt) + _now_tag_fn().
         With _now_tag_fn=lambda: "TAG", the path is predictable.
    What: Mirrors the formula in WanVideoGenerator.generate().
    Test: Pass prompt and tag; assert returned path matches what generate() would write.
    """
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    return tmp_path / f"wan_{prompt_hash}_TAG.mp4"


def _make_wan_gen(
    tmp_path: Path,
    *,
    rss_sampler: Any = None,
    config: AppConfig | None = None,
) -> Any:
    """Create a WanVideoGenerator with test-safe injectable defaults.

    Why: DRY helper so each test doesn't repeat the same constructor args.
    What: Sets wan_python to a nonexistent path (falls back to 'python'),
          _now_tag_fn to a constant, _poll_sleep to a no-op.
    Test: Used directly in each test — see individual test docstrings.
    """
    from xgen.generators.video import WanVideoGenerator

    return WanVideoGenerator(
        model_dir="/fake/model",
        wan_python="/nonexistent",
        config=config,
        _rss_sampler=rss_sampler,
        _poll_sleep=lambda _: None,  # no-op: avoids real sleep in tests
        _now_tag_fn=lambda: "TAG",
    )


def _mock_proc(*, poll_return: int | None = 0) -> MagicMock:
    """Return a mock Popen process.

    Why: Tests need a process that exits cleanly (poll → 0) or stays
         running (poll → None) depending on the scenario.
    What: Creates a MagicMock with pid=12345, poll() returning poll_return,
          and wait() returning 0.
    Test: Used inside fake_popen factories in each test.
    """
    proc = MagicMock()
    proc.pid = 12345
    proc.poll.return_value = poll_return
    proc.wait.return_value = 0
    return proc


# ---------------------------------------------------------------------------
# R1. Monitor kills the process group when sampled RSS exceeds the limit
# ---------------------------------------------------------------------------


class TestKillsWhenRssExceeded:
    """When the RSS sampler returns a value above the limit, the process group is killed."""

    def test_killpg_called_when_rss_over_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """os.killpg is called with SIGKILL when RSS exceeds the configured limit.

        Why: Verifies that the watchdog actually fires — the core safety property.
        What: Inject a sampler returning 200 GB; mock Popen so poll() returns None
              (process running); mock killpg; assert killpg called with SIGKILL.
        Test: mock_killpg.call_count > 0 after generate() raises RuntimeError.
        """
        proc = _mock_proc(poll_return=None)
        proc.wait.return_value = -9

        with (
            patch("subprocess.Popen", return_value=proc) as _,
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

    def test_proc_kill_called_as_fallback_when_killpg_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """proc.kill() is called as fallback when os.killpg raises OSError.

        Why: The process may have already exited between poll() and killpg();
             the fallback to proc.kill() prevents a spurious error masking the OOM.
        What: Inject over-limit sampler; make killpg raise OSError; assert
              proc.kill() is called and RuntimeError is still raised.
        Test: proc.kill.call_count > 0 and RuntimeError matches "Wan render aborted".
        """
        proc = _mock_proc(poll_return=None)
        proc.wait.return_value = -9

        with (
            patch("subprocess.Popen", return_value=proc),
            patch("os.killpg", side_effect=OSError("no such process")),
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

            proc.kill.assert_called()


# ---------------------------------------------------------------------------
# R2 & R3. RuntimeError contains GB figures and remediation hint
# ---------------------------------------------------------------------------


class TestKillRuntimeErrorMessage:
    """RuntimeError raised after kill contains RSS GB, limit GB, and remediation hint."""

    def test_error_message_contains_rss_and_limit_gb(self, tmp_path: Path) -> None:
        """RuntimeError message includes X.X GB (RSS) and Y.Y GB (limit).

        Why: Users need to see how much memory the render used vs the cap
             so they can tune --max-rss or reduce resolution/frames.
        What: Inject 200 GB sampler, 10 GB limit; assert message mentions both.
        Test: "200.0 GB" and "10.0 GB" appear in the error message.
        """
        proc = _mock_proc(poll_return=None)
        proc.wait.return_value = -9

        with (
            patch("subprocess.Popen", return_value=proc),
            patch("os.killpg"),
            patch("os.getpgid", return_value=9999),
        ):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(200 * _GB),
                config=AppConfig.model_construct(max_rss_gb=10.0),
            )
            req = _make_req(tmp_path)

            with pytest.raises(RuntimeError) as exc_info:
                gen.generate(req)

            msg = str(exc_info.value)
            assert "200.0 GB" in msg, f"Expected RSS GB in message; got: {msg}"
            assert "10.0 GB" in msg, f"Expected limit GB in message; got: {msg}"

    def test_error_message_contains_remediation_hint(self, tmp_path: Path) -> None:
        """RuntimeError message tells the user how to fix the OOM.

        Why: An OOM without actionable guidance is frustrating; users need to
             know about --max-rss and resolution/frames knobs.
        What: Trigger kill; assert message contains "--max-rss".
        Test: "--max-rss" in error message.
        """
        proc = _mock_proc(poll_return=None)
        proc.wait.return_value = -9

        with (
            patch("subprocess.Popen", return_value=proc),
            patch("os.killpg"),
            patch("os.getpgid", return_value=9999),
        ):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(200 * _GB),
                config=AppConfig.model_construct(max_rss_gb=10.0),
            )
            req = _make_req(tmp_path)

            with pytest.raises(RuntimeError) as exc_info:
                gen.generate(req)

            assert "--max-rss" in str(exc_info.value), (
                f"Expected '--max-rss' hint in error message; got: {exc_info.value}"
            )


# ---------------------------------------------------------------------------
# R4. No kill when RSS under limit and process exits 0
# ---------------------------------------------------------------------------


class TestNoKillWhenUnderLimit:
    """When RSS stays under the limit and the subprocess exits 0, no kill is issued."""

    def test_clean_exit_no_kill_returns_video_result(self, tmp_path: Path) -> None:
        """Under-limit RSS + exit-0 produces a VideoResult with no kill.

        Why: The watchdog must not interfere with successful renders; the normal
             path must remain unaffected.
        What: Inject 1 GB sampler (under any realistic limit); poll() returns
              None once then 0 (process exits); create the expected output file;
              assert no RuntimeError and VideoResult.path exists.
        Test: result.path exists and no RuntimeError is raised.
        """
        from xgen.generators.video import VideoResult

        # poll() returns None (running) on first call, then 0 (clean exit).
        proc = MagicMock()
        proc.pid = 12345
        proc.poll.side_effect = [None, 0]
        proc.wait.return_value = 0

        # Pre-create the output file so the file-existence guard passes.
        expected_path = _expected_output_path(tmp_path)
        expected_path.touch()

        with (
            patch("subprocess.Popen", return_value=proc),
            patch("os.killpg") as mock_killpg,
        ):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(1 * _GB),
            )
            req = _make_req(tmp_path)

            result = gen.generate(req)

            assert isinstance(result, VideoResult), "Expected a VideoResult on clean exit"
            mock_killpg.assert_not_called()

    def test_output_exists_check_still_runs_on_clean_exit(self, tmp_path: Path) -> None:
        """File-existence guard runs after a clean exit (no kill, exit 0).

        Why: A subprocess could exit 0 but produce no file (e.g. Wan bug or bad
             --output-path); the guard must catch this even when no OOM occurred.
        What: Inject under-limit sampler; poll() → 0; do NOT create output file;
              assert RuntimeError about missing file.
        Test: RuntimeError message mentions "produced no file".
        """
        proc = _mock_proc(poll_return=0)

        with patch("subprocess.Popen", return_value=proc):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(1 * _GB),
            )
            req = _make_req(tmp_path)

            with pytest.raises(RuntimeError, match="produced no file"):
                gen.generate(req)


# ---------------------------------------------------------------------------
# R5. Default RSS limit = 85 % of total RAM when no config
# ---------------------------------------------------------------------------


class TestDefaultRssLimit:
    """_compute_rss_limit() returns 85 % of total RAM when no config is provided."""

    def test_default_limit_is_85_percent_of_total_ram(self) -> None:
        """Default limit = int(0.85 * psutil.virtual_memory().total).

        Why: Confirms the formula constant (_WAN_RSS_HEADROOM = 0.85) is wired
             correctly so renders are killed before consuming all system memory.
        What: Mock psutil.virtual_memory().total to 64 GB; assert limit == 0.85 * 64 GB.
        Test: gen._compute_rss_limit() == int(0.85 * 64 * _GB).
        """
        from xgen.generators.video import WanVideoGenerator

        fake_total = int(64 * _GB)

        with patch("psutil.virtual_memory") as mock_vm:
            mock_vm.return_value.total = fake_total
            gen = WanVideoGenerator(
                model_dir="/fake/model",
                wan_python="/nonexistent",
            )
            limit = gen._compute_rss_limit()

        assert limit == int(0.85 * fake_total), (
            f"Expected {int(0.85 * fake_total)} bytes; got {limit}"
        )

    def test_default_limit_no_config_uses_psutil(self) -> None:
        """Without config, the limit is derived from psutil (not a hardcoded value).

        Why: Different machines have different RAM; the limit must scale with the
             actual hardware rather than assuming a fixed amount.
        What: Instantiate WanVideoGenerator with no config; assert _compute_rss_limit()
              returns a positive value (psutil.virtual_memory().total is always > 0).
        Test: gen._compute_rss_limit() > 0.
        """
        from xgen.generators.video import WanVideoGenerator

        gen = WanVideoGenerator(model_dir="/fake/model", wan_python="/nonexistent")
        assert gen._compute_rss_limit() > 0


# ---------------------------------------------------------------------------
# R6. config.max_rss_gb overrides the default
# ---------------------------------------------------------------------------


class TestConfigRssLimit:
    """_compute_rss_limit() uses config.max_rss_gb when explicitly configured."""

    def test_config_max_rss_gb_10_gives_correct_limit(self) -> None:
        """max_rss_gb=10 → limit = 10 * 1024**3.

        Why: Verifies that --max-rss 10 on the CLI (which sets max_rss_gb=10.0)
             is honoured by the subprocess watchdog.
        What: Pass config with max_rss_gb=10.0; assert _compute_rss_limit() == 10 GB.
        Test: gen._compute_rss_limit() == int(10 * _GB).
        """
        from xgen.generators.video import WanVideoGenerator

        config = AppConfig.model_construct(max_rss_gb=10.0)
        gen = WanVideoGenerator(
            model_dir="/fake/model",
            wan_python="/nonexistent",
            config=config,
        )
        assert gen._compute_rss_limit() == int(10.0 * _GB), (
            f"Expected {int(10.0 * _GB)} bytes; got {gen._compute_rss_limit()}"
        )

    def test_config_max_rss_gb_none_falls_back_to_psutil(self) -> None:
        """max_rss_gb=None falls back to 85 % of total RAM.

        Why: When the user doesn't set --max-rss, the config field is None;
             the watchdog must still apply a safe default limit.
        What: Pass config with max_rss_gb=None; mock psutil; assert limit = 0.85 * total.
        Test: gen._compute_rss_limit() == int(0.85 * fake_total).
        """
        from xgen.generators.video import WanVideoGenerator

        fake_total = int(32 * _GB)
        config = AppConfig.model_construct(max_rss_gb=None)

        with patch("psutil.virtual_memory") as mock_vm:
            mock_vm.return_value.total = fake_total
            gen = WanVideoGenerator(
                model_dir="/fake/model",
                wan_python="/nonexistent",
                config=config,
            )
            limit = gen._compute_rss_limit()

        assert limit == int(0.85 * fake_total), (
            f"Expected {int(0.85 * fake_total)} bytes for 32 GB machine; got {limit}"
        )


# ---------------------------------------------------------------------------
# R7. Non-zero subprocess exit raises RuntimeError
# ---------------------------------------------------------------------------


class TestNonZeroExitRaisesError:
    """When the subprocess exits with a non-zero code, RuntimeError is raised."""

    def test_exit_code_42_raises_runtime_error(self, tmp_path: Path) -> None:
        """Exit code 42 raises RuntimeError mentioning 42.

        Why: Non-zero exits indicate mlx-video failures (OOM in Wan, missing
             weights, Metal error, etc.) that must surface to the user.
        What: Mock poll() → 0 first iteration breaks immediately; actually we
              want it to return 42, so poll_return=42.
        Test: RuntimeError contains "42".
        """
        proc = _mock_proc(poll_return=42)

        with (
            patch("subprocess.Popen", return_value=proc),
        ):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(1 * _GB),
            )
            req = _make_req(tmp_path)

            with pytest.raises(RuntimeError, match="42"):
                gen.generate(req)

    def test_exit_code_1_raises_runtime_error(self, tmp_path: Path) -> None:
        """Exit code 1 raises RuntimeError mentioning 1.

        Why: Exit code 1 is the most common error exit; verify it is caught.
        What: poll() → 1 immediately; assert RuntimeError.
        Test: RuntimeError contains "code 1".
        """
        proc = _mock_proc(poll_return=1)

        with patch("subprocess.Popen", return_value=proc):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(1 * _GB),
            )
            req = _make_req(tmp_path)

            with pytest.raises(RuntimeError, match="code 1"):
                gen.generate(req)

    def test_nonzero_exit_does_not_raise_killed_error(self, tmp_path: Path) -> None:
        """Non-zero exit raises exit-code error, not the killed/OOM error.

        Why: Distinguishes a clean-but-failed render from an OOM kill so users
             get the right remediation hint.
        What: poll() → 1; assert "Wan render aborted" is NOT in the error.
        Test: "Wan render aborted" not in str(exc_info.value).
        """
        proc = _mock_proc(poll_return=1)

        with patch("subprocess.Popen", return_value=proc):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(1 * _GB),
            )
            req = _make_req(tmp_path)

            with pytest.raises(RuntimeError) as exc_info:
                gen.generate(req)

            assert "Wan render aborted" not in str(exc_info.value), (
                "Non-zero exit should raise exit-code error, not OOM error"
            )


# ---------------------------------------------------------------------------
# R8. Popen is called with start_new_session=True
# ---------------------------------------------------------------------------


class TestPopenStartNewSession:
    """WanVideoGenerator launches the subprocess with start_new_session=True."""

    def test_popen_called_with_start_new_session_true(self, tmp_path: Path) -> None:
        """start_new_session=True is passed to Popen so the group can be killed cleanly.

        Why: Without a new session, os.killpg cannot reach grandchildren spawned
             by mlx_video (e.g. Metal JIT compiler processes).
        What: Capture Popen kwargs; assert start_new_session=True is present.
        Test: popen_kwargs["start_new_session"] is True.
        """
        captured_kwargs: dict[str, Any] = {}
        proc = _mock_proc(poll_return=0)

        def fake_popen(cmd: list[str], **kwargs: Any) -> MagicMock:
            captured_kwargs.update(kwargs)
            # Create the expected output file.
            idx = cmd.index("--output-path")
            Path(cmd[idx + 1]).touch()
            return proc

        with patch("subprocess.Popen", side_effect=fake_popen):
            gen = _make_wan_gen(
                tmp_path,
                rss_sampler=lambda pid: int(1 * _GB),
            )
            req = _make_req(tmp_path)
            gen.generate(req)

        assert captured_kwargs.get("start_new_session") is True, (
            f"Expected start_new_session=True in Popen kwargs; got: {captured_kwargs}"
        )
