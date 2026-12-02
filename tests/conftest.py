"""Autouse test fixtures for the xgen test suite.

Why: Provides session-wide safety guards that prevent unit tests from
     accidentally spawning the real Wan/mlx_video renderer subprocess,
     which consumes ~100 GB RAM on each invocation, and ensures that any
     MemoryGuard threads started by a test are fully stopped and joined
     before the next test runs.
What: The _block_real_wan_subprocess autouse fixture wraps subprocess.Popen,
     subprocess.run, and subprocess.check_call for every non-integration test.
     Any call whose argv contains 'mlx_video', 'wan_2.generate', or '.venv-wan'
     raises a loud RuntimeError instead of spawning a real process.
     Tests that legitimately mock Popen (via monkeypatch or unittest.mock.patch)
     override this wrapper before generate() is called — the guard is bypassed
     because those mocks shadow subprocess.Popen before the dangerous call occurs.
     The _cleanup_rss_watchdog_after_test autouse fixture ensures the module-level
     _rss_watchdog is stopped and joined after every test (see its docstring for
     why this is critical on macOS Apple Silicon).
     The _configure_torch_threading_at_session_start fixture caps torch to a
     single thread so the interop-pool C++ destructor does not race against
     interpreter teardown (SIGSEGV / exit 139) on macOS.
Test: A test that calls WanVideoGenerator.generate() without mocking subprocess.Popen
     will receive RuntimeError("TEST SAFETY: real Wan subprocess launch blocked")
     instead of spawning a ~100 GB mlx_video process.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

# --- Deterministic plain-text CLI help rendering -----------------------------
# Why: Many tests assert that a literal flag (e.g. "--seed") appears in
#      `xflux ... --help` output captured via typer.testing.CliRunner.  When
#      colour output is *forced* — as the CI runner does (GitHub Actions
#      exports colour-forcing signals) — Rich styles each option token as
#      separate spans and emits ANSI between the dashes
#      (``\x1b[1m-\x1b[0m\x1b[1m-seed\x1b[0m``), so the literal substring
#      "--seed" is no longer present and ~40 help tests fail in CI while
#      passing locally (where captured output is a non-TTY and Rich stays
#      plain).  Rich only emits styling when ``Console.is_terminal`` is truthy,
#      so pinning it to False is the single, mechanism-independent guarantee of
#      plain output — it defeats every colour-forcing signal (FORCE_COLOR,
#      PY_COLORS, CLICOLOR_FORCE, or a forced ``force_terminal``) at the one
#      point Rich consults before colourising.  The env normalisation below is
#      belt-and-suspenders for any code path that reads the environment
#      directly.  Applied at import time, before any CliRunner.invoke builds a
#      Console.  No test asserts on ANSI/colour, so forcing plain output is safe.
# What: Forces rich.console.Console.is_terminal to False for the whole test
#      session and clears/sets the standard colour env vars.
# Test: `env FORCE_COLOR=1 make check` passes; "--seed" in `xgen video --help`.
import rich.console as _rich_console  # noqa: E402

_rich_console.Console.is_terminal = property(lambda self: False)  # type: ignore[method-assign]

for _force_colour_var in ("FORCE_COLOR", "PY_COLORS", "CLICOLOR_FORCE"):
    os.environ.pop(_force_colour_var, None)
os.environ["NO_COLOR"] = "1"
os.environ["TERM"] = "dumb"

# Substrings that uniquely identify the real Wan/mlx_video renderer command.
# A subprocess call is considered dangerous if its argv contains ANY of these.
_WAN_DANGER_MARKERS: tuple[str, ...] = ("mlx_video", "wan_2.generate", ".venv-wan")


def _is_dangerous_wan_cmd(args: Any) -> bool:
    """Return True when the command targets the real Wan/mlx_video renderer.

    Why: We need to distinguish the real Wan renderer invocation from harmless
         subprocess calls (e.g. ffmpeg assembly in SimpleFrameVideoGenerator tests).
    What: Joins all argv tokens into a single string and checks for the three
         danger markers that uniquely identify the mlx_video Wan renderer subprocess.
    Test: Pass ['python', '-m', 'mlx_video.models.wan_2.generate']; assert True.
          Pass ['/usr/bin/ffmpeg', '-y', '-f', 'concat', '-safe', '0']; assert False.
    """
    if isinstance(args, list | tuple):
        cmd_str = " ".join(str(a) for a in args)
    else:
        cmd_str = str(args)
    return any(marker in cmd_str for marker in _WAN_DANGER_MARKERS)


@pytest.fixture(autouse=True)
def _block_real_wan_subprocess(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None]:
    """Belt-and-suspenders guard: block the real Wan/mlx_video subprocess in unit tests.

    Why: The real Wan renderer (~100 GB RSS) must never be spawned during
         'make check'. Any test that calls WanVideoGenerator.generate() without
         mocking subprocess.Popen would silently trigger a 100 GB memory spike
         and potentially OOM the machine.
    What: For every non-integration test, replaces subprocess.Popen, subprocess.run,
         and subprocess.check_call with versions that raise RuntimeError immediately
         if the command argv contains any of the _WAN_DANGER_MARKERS.
         Tests that legitimately mock Popen (via monkeypatch.setattr or
         unittest.mock.patch) replace subprocess.Popen AFTER this guard is installed
         and therefore bypass the guard entirely — only un-mocked calls to the real
         renderer are blocked.
    Test: A test that calls WanVideoGenerator.generate() without mocking Popen
         will raise RuntimeError("TEST SAFETY: real Wan subprocess launch blocked")
         and fail loudly rather than spawning the real renderer.
    """
    # Integration tests are allowed to spawn the real renderer (they are
    # explicitly marked and deselected by default in addopts).
    if request.node.get_closest_marker("integration"):
        yield
        return

    _original_popen = subprocess.Popen
    _original_run = subprocess.run
    _original_check_call = subprocess.check_call

    def _guarded_popen(args: Any, **kwargs: Any) -> Any:
        if _is_dangerous_wan_cmd(args):
            raise RuntimeError(
                "TEST SAFETY: real Wan subprocess launch blocked — "
                "mock subprocess.Popen in this test"
            )
        return _original_popen(args, **kwargs)

    def _guarded_run(args: Any, **kwargs: Any) -> Any:
        if _is_dangerous_wan_cmd(args):
            raise RuntimeError(
                "TEST SAFETY: real Wan subprocess launch blocked — mock subprocess.run in this test"
            )
        return _original_run(args, **kwargs)

    def _guarded_check_call(args: Any, **kwargs: Any) -> Any:
        if _is_dangerous_wan_cmd(args):
            raise RuntimeError(
                "TEST SAFETY: real Wan subprocess launch blocked — "
                "mock subprocess.check_call in this test"
            )
        return _original_check_call(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _guarded_popen)
    monkeypatch.setattr(subprocess, "run", _guarded_run)
    monkeypatch.setattr(subprocess, "check_call", _guarded_check_call)

    yield


@pytest.fixture(autouse=True, scope="session")
def _preload_mlx_core_at_session_start() -> None:
    """Pre-load mlx.core once at session start to prevent double Metal initialization.

    Why: On macOS Apple Silicon, initialising the Metal GPU (triggered by the
         first ``import mlx.core``) a second time in the same process causes
         SIGABRT (exit 134).  The double-load scenario:
           1. test_generators.py uses ``patch.dict("sys.modules", {mflux_mocks})``
              to mock mflux.  At the moment the context is entered, mlx.core has
              not been imported yet, so the snapshot does NOT contain it.
           2. Inside the context, ``gen.generate(req)`` → ``_ensure_mlx_configured``
              → ``apply_memory_limits`` → ``import mlx.core`` adds mlx.core to
              sys.modules.
           3. The ``patch.dict`` context exits and RESTORES sys.modules to the
              snapshot → mlx.core is removed from sys.modules.
           4. A later test calls ``_resolve(...)`` → ``import mlx.core`` → Python
              runs ``exec_module`` (full fresh load) → Metal re-initialisation →
              SIGABRT.
         Pre-loading mlx.core here (once, before any test runs) ensures it is
         present in sys.modules BEFORE the first ``patch.dict`` snapshot is taken.
         ``patch.dict`` therefore includes mlx.core in the saved state and
         correctly restores it on exit — preventing the double-load.
    What: On macOS, imports mlx.core silently and ignores ImportError when mlx is
         absent (the shim handles that via _noop already).  Does nothing on other
         platforms (Linux CI).  Session scope guarantees one import per process.
    Test: Immediately after session start, sys.modules.get("mlx.core") is not
         None on a system with mlx installed.  Subsequent patch.dict contexts
         in test_generators.py will save and restore it, so test_memory.py tests
         that call _resolve() never trigger a second exec_module for mlx.core.
    """
    # The Metal double-init this guards against is macOS-only. On Linux CI mlx is
    # not installed, and a CUDA mlx build without a GPU can raise more than
    # ImportError at import — so only attempt the pre-load on macOS.
    if sys.platform != "darwin":
        return
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        pass


@pytest.fixture(autouse=True, scope="session")
def _configure_torch_threading_at_session_start() -> None:
    """Cap torch to one CPU thread so its C++ interop-pool destructor exits cleanly.

    Why: mflux.models.common.cli.save (loaded lazily by test_video_part_b tests)
         imports `transformers`, which imports `torch`.  PyTorch initialises a
         multi-threaded C++ interop ThreadPool on first use.  At interpreter
         shutdown the pool's destructor races against CPython teardown, producing
         SIGSEGV → exit 139 on macOS Apple Silicon.  This is a known upstream issue
         (pytorch/pytorch#45094).  The fix is to call set_num_interop_threads(1)
         BEFORE torch spawns any interop threads — conftest session-start is the
         only reliable place to do this (the flag cannot be changed after the pool
         is created).  Limiting to 1 interop thread also means there are no threads
         to race, so teardown is safe.  set_num_threads(1) is included for
         completeness (reduces OpenMP noise during test runs).
    What: Calls torch.set_num_threads(1) and torch.set_num_interop_threads(1);
         ignores ImportError when torch is absent (e.g. in a CI env without it).
         Does NOT suppress any test failures — it only prevents the post-teardown
         crash.
    Test: After the fixture runs, torch.get_num_interop_threads() == 1 (if torch
         is installed).  make check exits 0, not 139.
    """
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:  # noqa: BLE001 — ImportError or RuntimeError if already set
        pass


# --- Deterministic process exit once torch is loaded (issue #40) -------------
# Holds the exit status pytest computed, so pytest_unconfigure can hand exactly
# that status to the kernel. A list (not a bare int) keeps the module-level
# state assignable from a plain function without a `global` statement.
_PYTEST_EXIT_STATUS: list[int] = []


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Record pytest's own exit status for _hard_exit_after_torch below.

    Why: The hard-exit hook must report the REAL result of the run — a failing
         suite has to stay failing. pytest_unconfigure is not given the exit
         status, so it is captured here, at the one hook that receives it.
    What: Appends int(exitstatus) to _PYTEST_EXIT_STATUS. exitstatus is a
         pytest.ExitCode (an IntEnum), so int() is exact, not lossy.
    Test: `tests/test_conftest_hard_exit.py::test_exit_status_is_propagated`
         runs a passing and a failing throwaway suite in a subprocess and
         asserts the observed process exit codes are 0 and 1.
    """
    _PYTEST_EXIT_STATUS.append(int(exitstatus))


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config: pytest.Config) -> None:
    """Skip C++ global-destructor finalization when torch was loaded (#40).

    Why: PyTorch's global C++ ThreadPool destructor races with CPython teardown
         on macOS Apple Silicon, so a run whose every test PASSED can still die
         with `Py_Exit -> exit -> __cxa_finalize_ranges -> ThreadPool::~ThreadPool
         -> SIGSEGV`, making `make check` exit 139 (128 + SIGSEGV). Capping torch
         to one interop thread (see _configure_torch_threading_at_session_start)
         narrows the window but cannot close it — the destructor still runs, and
         the ~250 daemon `xgen-api-worker` threads the API tests leave behind are
         alive across the same teardown. os._exit hands the status straight to the
         kernel without running C++ global destructors, atexit handlers, or
         interpreter finalization, so the race has no window at all.
    What: Runs trylast, so every other plugin's unconfigure (pytest-cov, the
         terminal reporter's summary, cacheprovider) has already completed. Does
         nothing unless torch actually made it into sys.modules — a torch-free
         session exits normally. Flushes logging and both streams first, because
         os._exit discards buffered output, then exits with the status pytest
         computed. The only atexit handler the test process registers is
         xgen.api.app's vault detach, and _reset_vault_state_after_test has
         already cleared xgen.vault._active_root, so that handler is a no-op.
    Test: `tests/test_conftest_hard_exit.py` — a passing subprocess suite exits 0,
         a failing one still exits 1, and the terminal summary is not truncated.
    """
    if "torch" not in sys.modules:
        return

    status = _PYTEST_EXIT_STATUS[-1] if _PYTEST_EXIT_STATUS else 0
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


@pytest.fixture(autouse=True)
def _reset_vault_state_after_test() -> Generator[None]:
    """Reset xgen.vault's module-level unlocked flag after every test.

    Why: The private vault's unlocked/locked state lives in process memory
         (xgen.vault._active_root). A test that (with a mocked hdiutil) unlocks
         the vault would otherwise leak that state into later tests — making
         config._resolve_output_base redirect writes into a stale mountpoint —
         and would leave a set flag for the process-exit atexit hook to act on.
         Clearing it after each test keeps every test starting from "locked",
         matching a fresh server.
    What: After each test, sets xgen.vault._active_root back to None. Never
         touches hdiutil (unit tests always mock subprocess.run there).
    Test: A test that mocks unlock() and leaves the vault open does not affect
         the next test's is_unlocked() (which reads False again).
    """
    yield
    import xgen.vault as _vault_mod

    _vault_mod._active_root = None


@pytest.fixture(autouse=True)
def _cleanup_rss_watchdog_after_test() -> Generator[None]:
    """Stop and join the module-level RSS watchdog after every test.

    Why: Some tests (e.g. test_generators.py tests that call
         MFluxImageGenerator.generate()) indirectly start a real MemoryGuard
         thread via _ensure_mlx_configured() when .env sets XGEN_MAX_MEMORY_GB.
         Without this cleanup, that psutil thread outlives the test. On macOS
         Apple Silicon, a live psutil thread concurrent with a fresh mlx.core
         Metal initialisation in a later test triggers SIGABRT (exit 134).
         Joining (not just stopping) ensures the thread is truly dead before
         the next test begins — stop() only sets an event; it does not wait
         for the thread to exit.
    What: After each test, reads xgen.config._rss_watchdog; if set, calls
         stop() and joins the underlying thread (up to 2 s), then clears
         _rss_watchdog to None so the next test starts from a clean state.
    Test: Run test_generators.py::TestModelCache::test_flux1_constructed_once
         immediately before test_memory.py::TestMlxShim::test_shim_noop_for_unknown_attr;
         without this fixture the suite SIGABRTs; with it both tests pass.
    """
    yield
    import xgen.config as _cfg_mod

    guard = _cfg_mod._rss_watchdog
    if guard is not None:
        guard.stop()
        if guard._thread is not None:
            guard._thread.join(timeout=2.0)
        _cfg_mod._rss_watchdog = None


@pytest.fixture(autouse=True)
def _isolate_xflux_support_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default XGEN_SUPPORT_DIR to an isolated tmp dir for every test.

    Why: xgen.paths._xflux_support_dir() — used by presets/themes/style-template
         loaders AND (since the warm-model-manager work) by
         xgen.settings_store.SettingsStore's default settings.json path, which
         xgen.api.app.create_app() constructs unconditionally — resolves to the
         REAL ~/Library/Application Support/xflux directory unless
         XGEN_SUPPORT_DIR is set. Without this guard, any test fixture that
         builds an AppConfig/create_app() without an explicit override (most
         of them) would read/write the developer's real settings.json (and
         risk touching real presets/themes/style-templates) on every test run.
    What: Sets XGEN_SUPPORT_DIR to tmp_path / "xflux-support" for the
         duration of each test. Tests that specifically need to exercise the
         XGEN_SUPPORT_DIR-unset / real-Path.home() fallback path already call
         monkeypatch.delenv("XGEN_SUPPORT_DIR") themselves (see
         tests/test_paths.py, tests/test_style_api.py's _fake_home) — that
         call removes this default for the remainder of that one test only;
         monkeypatch's per-test teardown restores the ambient environment
         afterward regardless.
    Test: Any test constructing AppConfig()/create_app() with no explicit
         settings_path/XGEN_SUPPORT_DIR override never touches the real
         ~/Library/Application Support/xflux directory (verified indirectly —
         no test in the suite asserts on real-home paths without first
         overriding this fixture's default via delenv + its own Path.home()
         patch).

         Also pre-seeds settings.json with keep_warm=false at that isolated
         location (see this fixture's second paragraph below) — every
         create_app() built by an existing test therefore keeps the
         pre-warm-manager per-job-unload behaviour by default, unless a test
         explicitly opts into keep_warm via PUT /v1/settings or by
         constructing its own xgen.warm_manager.WarmModelManager directly
         (as tests/test_warm_manager.py does).
    """
    support_dir = tmp_path / "xflux-support"
    monkeypatch.setenv("XGEN_SUPPORT_DIR", str(support_dir))

    # xgen.api.app.create_app() always constructs a WarmModelManager, and
    # Settings.keep_warm defaults to True in PRODUCTION — meaning, without
    # this seed, the FIRST job any existing test's app runs would hold the
    # render lock warm past that job's completion. Almost no pre-existing
    # test explicitly evicts afterward (that behaviour didn't exist before
    # this feature), so a leaked warm hold would leave xgen.render_lock's
    # process-wide depth counter non-zero for the rest of the pytest
    # session — corrupting every later test's render_lock() calls,
    # regardless of _isolate_render_lock_path's per-test file isolation
    # (the depth counter is process-global, not keyed by lock path). Seeding
    # keep_warm=false here keeps every test's default behaviour identical to
    # "evict after every job" (today's pre-Stage-1 behaviour) unless a test
    # deliberately opts in.
    support_dir.mkdir(parents=True, exist_ok=True)
    (support_dir / "settings.json").write_text(
        json.dumps({"keep_warm": False, "idle_ttl_seconds": 300, "debug_logs": False})
    )


@pytest.fixture(autouse=True)
def _isolate_xflux_logs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default XGEN_LOGS_DIR to an isolated tmp dir for every test.

    Why: xgen.paths._xflux_logs_dir() — used by the develop pipeline's
         debug-logging feature (xgen.develop.pipeline._DevelopDebugLog,
         gated by the settings_store debug_logs flag) — resolves to the REAL
         ~/Library/Logs/xflux directory unless XGEN_LOGS_DIR is set. Every
         existing test's pre-seeded settings.json has debug_logs=False (see
         _isolate_xflux_support_dir above), so this is a belt-and-suspenders
         guard for any test that deliberately flips debug_logs=True — it
         must never write into the developer's real ~/Library/Logs directory.
    What: Sets XGEN_LOGS_DIR to tmp_path / "xflux-logs" for the duration of
         each test. Tests that specifically need to exercise the
         XGEN_LOGS_DIR-unset / real-Path.home() fallback path call
         monkeypatch.delenv("XGEN_LOGS_DIR") themselves (see
         tests/test_paths.py), restored automatically at test teardown.
    Test: Any test enabling debug_logs=True with no explicit XGEN_LOGS_DIR
         override never touches the real ~/Library/Logs/xflux directory.
    """
    monkeypatch.setenv("XGEN_LOGS_DIR", str(tmp_path / "xflux-logs"))


@pytest.fixture(autouse=True)
def _isolate_render_lock_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default XGEN_RENDER_LOCK_PATH to an isolated tmp file for every test.

    Why: xgen.api.app.create_app() now always constructs a WarmModelManager,
         and JobManager's worker calls WarmModelManager.note_activity() after
         EVERY job — which, since Settings.keep_warm defaults to True,
         acquires the REAL machine-global render_lock (unless render_lock_path
         is overridden) and HOLDS it warm past the end of the job. A test that
         never explicitly evicts (nearly all of them — eviction is a Stage 1
         behaviour most tests have no reason to exercise) would leave that
         lock's fd open and xgen.render_lock's process-wide depth counter
         non-zero for the REST of the pytest session — silently corrupting
         every later test that calls render_lock() (including the CLI-driven
         develop-pipeline tests and xgen.render_lock's own test suite), and
         risking real contention with a concurrently-running `xflux` process
         on the developer's machine. Isolating the lock path by default
         closes this off entirely.
    What: Sets XGEN_RENDER_LOCK_PATH to tmp_path / "xflux-render.lock" for
         the duration of each test. xgen.render_lock.render_lock() itself
         still runs for real against this per-test file — only the SHARED,
         machine-global default path is avoided. A test that specifically
         needs the true unset-env-var default (see
         tests/test_config.py::test_render_lock_path_default_unchanged) calls
         monkeypatch.delenv("XGEN_RENDER_LOCK_PATH") itself first.
    Test: AppConfig(_env_file=None).render_lock_path != the real
         ~/.xgen/render.lock path during any test that does not explicitly
         delenv this override.
    """
    monkeypatch.setenv("XGEN_RENDER_LOCK_PATH", str(tmp_path / "xflux-render.lock"))
