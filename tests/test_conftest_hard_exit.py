"""Contract tests for the conftest hard-exit hook that fixes issue #40.

Why: `tests/conftest.py` calls ``os._exit`` at ``pytest_unconfigure`` so PyTorch's
     global C++ ThreadPool destructor never runs and cannot SIGSEGV the process
     after a fully successful run. ``os._exit`` is a blunt instrument: if it ever
     reported the wrong status it would turn a RED suite green, which is far worse
     than the flaky 139 it replaces. These tests pin the three properties that make
     it safe — a passing run exits 0, a FAILING run still exits non-zero, and a
     session that never loaded torch exits through normal interpreter shutdown.
What: Each test writes a throwaway one-test suite plus a `conftest.py` into
     ``tmp_path`` and runs pytest on it in a subprocess, so a mistake in the hook
     kills that child rather than this suite. The child's conftest loads the REAL
     hook functions out of ``tests/conftest.py`` by path — the functions under test
     are the shipped ones, not copies — while leaving the autouse fixtures behind.
     torch presence is simulated with an empty stand-in module because the hook
     gates on ``"torch" in sys.modules`` and nothing more; that keeps these tests
     fast and runnable without torch installed.
     Whether the hard exit actually fired is observed through an ``atexit`` handler
     registered by the child: ``os._exit`` skips atexit, so the marker's ABSENCE is
     positive evidence the hook ran, and its presence is evidence it did not.
Test: This module is itself the test.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_CONFTEST = Path(__file__).with_name("conftest.py")

_ATEXIT_MARKER = "XGEN-ATEXIT-RAN"

# Child conftest: re-exports the real hooks, and optionally plants a stand-in
# `torch` in sys.modules so the hook's gate sees a torch-loaded session.
_CHILD_CONFTEST = """
import importlib.util as _ilu
import sys as _sys
import types as _types

{torch_setup}

_spec = _ilu.spec_from_file_location("xgen_conftest_under_test", r"{conftest}")
assert _spec is not None and _spec.loader is not None
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

pytest_sessionfinish = _mod.pytest_sessionfinish
pytest_unconfigure = _mod.pytest_unconfigure
"""

_CHILD_TEST = """
import atexit
import sys

atexit.register(lambda: print("{marker}", file=sys.stderr))


def test_child():
    assert {outcome}
"""


def _run_child(
    tmp_path: Path, *, torch_loaded: bool, outcome: bool
) -> subprocess.CompletedProcess[str]:
    """Run a one-test pytest session in a subprocess under the real hooks."""
    torch_setup = (
        '_sys.modules.setdefault("torch", _types.ModuleType("torch"))'
        if torch_loaded
        else '_sys.modules.pop("torch", None)'
    )
    (tmp_path / "conftest.py").write_text(
        _CHILD_CONFTEST.format(torch_setup=torch_setup, conftest=_REPO_CONFTEST)
    )
    (tmp_path / "test_child.py").write_text(
        _CHILD_TEST.format(marker=_ATEXIT_MARKER, outcome=outcome)
    )
    return subprocess.run(
        [sys.executable, "-m", "pytest", "test_child.py", "-q", "--no-header"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_passing_session_exits_zero_through_the_hard_exit(tmp_path: Path) -> None:
    """A green run reports 0 — and reports it via os._exit, not normal teardown."""
    proc = _run_child(tmp_path, torch_loaded=True, outcome=True)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    # The summary is printed before pytest_unconfigure, so the hard exit must not
    # have truncated it.
    assert "1 passed" in proc.stdout, proc.stdout
    # atexit never ran => os._exit was taken, i.e. the hook really fired.
    assert _ATEXIT_MARKER not in proc.stderr, proc.stderr


def test_failing_session_still_exits_nonzero(tmp_path: Path) -> None:
    """The hard exit must never launder a red suite into a green one."""
    proc = _run_child(tmp_path, torch_loaded=True, outcome=False)

    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "1 failed" in proc.stdout, proc.stdout
    assert _ATEXIT_MARKER not in proc.stderr, proc.stderr


def test_torch_free_session_exits_normally(tmp_path: Path) -> None:
    """Without torch there is no destructor to dodge, so nothing is bypassed."""
    proc = _run_child(tmp_path, torch_loaded=False, outcome=True)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1 passed" in proc.stdout, proc.stdout
    # atexit DID run => normal interpreter shutdown, hook returned early.
    assert _ATEXIT_MARKER in proc.stderr, proc.stderr
