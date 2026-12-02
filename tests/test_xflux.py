"""Tests for bin/xflux launcher script.

Why: The launcher is the primary user-facing entry point; basic correctness
     (syntax, executable bit, shebang, help output, doctor JSON) must be
     verifiable without model downloads or internet access.
What: Checks file properties, bash -n syntax check, optional shellcheck,
      xflux help output, and xflux doctor --json produces valid JSON.
Test: Run via pytest with no special env — all tests must pass offline.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent
BIN_XFLUX = REPO_ROOT / "bin" / "xflux"


def _run(
    *args: str,
    env: dict[str, str] | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess, capturing stdout+stderr, never raising on non-zero exit."""
    merged_env = {**os.environ, **(env or {})}
    return subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=merged_env,
    )


# ---------------------------------------------------------------------------
# File-level checks (no subprocess needed)
# ---------------------------------------------------------------------------


def test_xflux_file_exists() -> None:
    """bin/xflux must exist in the repository.

    Why: CI and install-cli both depend on the file being present.
    What: Asserts the Path exists and is a regular file (not a dir).
    Test: Direct path check — trivially fast.
    """
    assert BIN_XFLUX.exists(), f"bin/xflux not found at {BIN_XFLUX}"
    assert BIN_XFLUX.is_file()


def test_xflux_is_executable() -> None:
    """bin/xflux must have the executable bit set for the owner.

    Why: `make install-cli` symlinks it; if it's not +x, it won't run.
    What: Checks S_IXUSR on the file mode via os.stat.
    Test: stat() the file and assert executable bit present.
    """
    mode = BIN_XFLUX.stat().st_mode
    assert mode & stat.S_IXUSR, "bin/xflux is not executable (missing S_IXUSR)"


def test_xflux_shebang() -> None:
    """bin/xflux must start with #!/usr/bin/env bash.

    Why: The shebang determines which interpreter runs the script.
    What: Reads the first line of the file (no subprocess required).
    Test: Assert first line equals the expected shebang string.
    """
    first_line = BIN_XFLUX.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "#!/usr/bin/env bash", f"Unexpected shebang: {first_line!r}"


# ---------------------------------------------------------------------------
# Bash syntax check
# ---------------------------------------------------------------------------


def test_xflux_bash_syntax() -> None:
    """bash -n bin/xflux must exit 0 (no syntax errors).

    Why: Catches typos, unclosed brackets, etc. without running the script.
    What: Runs `bash -n bin/xflux`; asserts return code is 0.
    Test: bash must be available; skip if not (extremely unlikely on macOS/Linux).
    """
    if not shutil.which("bash"):
        pytest.skip("bash not found on PATH")

    result = _run("bash", "-n", str(BIN_XFLUX))
    assert result.returncode == 0, f"bash -n reported syntax errors:\n{result.stderr}"


# ---------------------------------------------------------------------------
# Optional shellcheck
# ---------------------------------------------------------------------------


def test_xflux_shellcheck_optional() -> None:
    """shellcheck bin/xflux should pass (skipped gracefully if not installed).

    Why: shellcheck catches common bash pitfalls beyond syntax errors.
    What: Runs `shellcheck bin/xflux`; asserts return code is 0.
    Test: Skips cleanly when shellcheck is not installed.
    """
    if not shutil.which("shellcheck"):
        pytest.skip("shellcheck not installed — skipping optional lint")

    result = _run("shellcheck", str(BIN_XFLUX))
    assert result.returncode == 0, f"shellcheck reported issues:\n{result.stdout}\n{result.stderr}"


# ---------------------------------------------------------------------------
# help subcommand — must not invoke uv run xgen (no venv dependency)
# ---------------------------------------------------------------------------


def test_xflux_help_exits_zero() -> None:
    """xflux help must exit 0 and not require the venv to exist.

    Why: Agents should be able to discover launcher subcommands before setup.
    What: Runs ./bin/xflux help with a controlled XGEN_HOME; checks exit code.
    Test: Pass XGEN_HOME so the script doesn't try to uv-run anything.
    """
    result = _run(
        str(BIN_XFLUX),
        "help",
        env={"XGEN_HOME": str(REPO_ROOT), "PATH": os.environ.get("PATH", "")},
    )
    assert result.returncode == 0, f"xflux help exited non-zero:\n{result.stderr}"


def test_xflux_help_content() -> None:
    """xflux help output must mention the four launcher subcommands.

    Why: Verifies the help text isn't empty and covers setup/doctor/setup-wan.
    What: Checks that key subcommand names appear in stdout.
    Test: String membership checks on combined output.
    """
    result = _run(
        str(BIN_XFLUX),
        "help",
        env={"XGEN_HOME": str(REPO_ROOT), "PATH": os.environ.get("PATH", "")},
    )
    output = result.stdout + result.stderr
    for keyword in ("setup", "doctor", "setup-wan", "xgen"):
        assert keyword in output, (
            f"Expected keyword {keyword!r} not found in xflux help output:\n{output}"
        )


def test_xflux_xflux_help_flag() -> None:
    """xflux --xflux-help must behave identically to xflux help.

    Why: Agents may pass the flag form; both aliases must work.
    What: Checks exit 0 and that output contains 'setup'.
    Test: Matches help / --xflux-help output at keyword level.
    """
    result = _run(
        str(BIN_XFLUX),
        "--xflux-help",
        env={"XGEN_HOME": str(REPO_ROOT), "PATH": os.environ.get("PATH", "")},
    )
    assert result.returncode == 0
    assert "setup" in (result.stdout + result.stderr)


# ---------------------------------------------------------------------------
# doctor --json — must not require model generation
# ---------------------------------------------------------------------------


def test_xflux_doctor_json_is_valid_json() -> None:
    """xflux doctor --json must emit parseable JSON and exit 0.

    Why: Agents parse the JSON output to check environment state before running.
    What: Runs the doctor subcommand with XGEN_HOME set; parses stdout as JSON.
    Test: json.loads() must not raise; checks a few expected keys are present.
    """
    result = _run(
        str(BIN_XFLUX),
        "doctor",
        "--json",
        env={
            "XGEN_HOME": str(REPO_ROOT),
            "HF_HOME": "/tmp/xflux_test_hf_home_nonexistent",
            "PATH": os.environ.get("PATH", ""),
        },
    )
    assert result.returncode == 0, f"xflux doctor --json exited non-zero:\n{result.stderr}"

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        pytest.fail(
            f"xflux doctor --json emitted invalid JSON: {exc}\nstdout was:\n{result.stdout}"
        )

    # Check required keys exist (values depend on environment, so we only check presence).
    required_keys = {
        "project_root",
        "uv_version",
        "main_venv_exists",
        "python_version",
        "hf_home",
        "hf_home_exists",
        "ffmpeg_available",
        "wan_venv_path",
        "wan_venv_exists",
        "wan_model_dir",
        "wan_model_exists",
        "disk_free",
        "personas",
    }
    missing = required_keys - set(data.keys())
    assert not missing, f"doctor --json missing keys: {missing}"

    # personas block must be a dict with the sub-keys bundled_agents, bundled_skills,
    # agents (list), and skills (list).  Values are environment-dependent; shape is not.
    personas_block = data["personas"]
    assert isinstance(personas_block, dict), (
        f"doctor --json 'personas' must be a dict, got {type(personas_block)!r}"
    )
    for sub_key in ("bundled_agents", "bundled_skills", "agents", "skills"):
        assert sub_key in personas_block, (
            f"doctor --json personas block missing key {sub_key!r}: {personas_block}"
        )


def test_xflux_doctor_json_boolean_types() -> None:
    """doctor --json boolean fields must be JSON booleans (not strings).

    Why: Agents do truthiness checks on these fields; strings would cause bugs.
    What: Parses JSON and asserts the *_exists and *_available fields are bool.
    Test: isinstance() checks on each boolean field.
    """
    result = _run(
        str(BIN_XFLUX),
        "doctor",
        "--json",
        env={
            "XGEN_HOME": str(REPO_ROOT),
            "HF_HOME": "/tmp/xflux_test_hf_home_nonexistent",
            "PATH": os.environ.get("PATH", ""),
        },
    )
    assert result.returncode == 0

    data = json.loads(result.stdout)
    bool_fields = [
        "main_venv_exists",
        "hf_home_exists",
        "ffmpeg_available",
        "wan_venv_exists",
        "wan_model_exists",
    ]
    for field in bool_fields:
        assert isinstance(data[field], bool), (
            f"doctor --json field {field!r} should be bool, got {type(data[field])!r} = {data[field]!r}"
        )


def test_xflux_doctor_json_project_root() -> None:
    """doctor --json project_root must match the XGEN_HOME we passed.

    Why: Ensures the root-resolution logic works with an explicit override.
    What: Sets XGEN_HOME; checks that project_root in JSON equals that value.
    Test: Simple string equality on data['project_root'].
    """
    result = _run(
        str(BIN_XFLUX),
        "doctor",
        "--json",
        env={
            "XGEN_HOME": str(REPO_ROOT),
            "HF_HOME": "/tmp/xflux_test_hf_home_nonexistent",
            "PATH": os.environ.get("PATH", ""),
        },
    )
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["project_root"] == str(REPO_ROOT), (
        f"project_root mismatch: got {data['project_root']!r}, expected {REPO_ROOT!r}"
    )


def test_xflux_doctor_json_hf_home_nonexistent() -> None:
    """doctor --json must report hf_home_exists=false for a non-existent path.

    Why: Agents check this flag to know whether models can be loaded.
    What: Sets HF_HOME to a path that does not exist; checks the JSON flag.
    Test: Asserts hf_home_exists is False and hf_home matches the value we set.
    """
    fake_hf = "/tmp/xflux_test_absolutely_nonexistent_hfhome_99"
    result = _run(
        str(BIN_XFLUX),
        "doctor",
        "--json",
        env={
            "XGEN_HOME": str(REPO_ROOT),
            "HF_HOME": fake_hf,
            "PATH": os.environ.get("PATH", ""),
        },
    )
    assert result.returncode == 0
    data = json.loads(result.stdout)
    assert data["hf_home"] == fake_hf
    assert data["hf_home_exists"] is False


# ---------------------------------------------------------------------------
# doctor text (no --json) — smoke check only
# ---------------------------------------------------------------------------


def test_xflux_doctor_text_exits_zero() -> None:
    """xflux doctor (text mode) must exit 0 and emit non-empty output.

    Why: Human operators use the text mode; it must not crash.
    What: Checks exit code and that stdout+stderr is non-empty.
    Test: Quick string length check on combined output.
    """
    result = _run(
        str(BIN_XFLUX),
        "doctor",
        env={
            "XGEN_HOME": str(REPO_ROOT),
            "HF_HOME": "/tmp/xflux_test_hf_home_nonexistent",
            "PATH": os.environ.get("PATH", ""),
        },
    )
    assert result.returncode == 0, f"xflux doctor exited non-zero:\n{result.stderr}"
    combined = result.stdout + result.stderr
    assert len(combined) > 50, "doctor output unexpectedly short"


# ---------------------------------------------------------------------------
# Missing uv guard
# ---------------------------------------------------------------------------


def test_xflux_missing_uv_prints_error() -> None:
    """When uv is not on PATH, xflux must exit non-zero with an actionable message.

    Why: Users on a fresh machine need to know how to install uv.
    What: Sets PATH to /bin:/usr/bin (bash + POSIX utils but NOT uv); checks
          that the error message mentions 'uv'.
    Test: Assert returncode != 0 and 'uv' appears in the error output.
    """
    # /bin and /usr/bin give us bash, env, and POSIX utils without uv.
    restricted_path = "/bin:/usr/bin"

    result = _run(
        str(BIN_XFLUX),
        "image",
        "test prompt",
        env={
            "XGEN_HOME": str(REPO_ROOT),
            "PATH": restricted_path,
        },
    )
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert "uv" in combined, f"Expected 'uv' in error output, got:\n{combined}"


# ---------------------------------------------------------------------------
# Git executable-bit check (separate concern from stat check above)
# ---------------------------------------------------------------------------


def test_xflux_git_mode_is_executable() -> None:
    """bin/xflux must be committed to git with mode 100755 (not 100644).

    Why: git checkout on a fresh clone must yield an executable file.
    What: Runs git ls-files -s bin/xflux; asserts mode starts with 100755.
    Test: Skip gracefully if git is not available.
    """
    if not shutil.which("git"):
        pytest.skip("git not found — skipping mode check")

    result = _run("git", "-C", str(REPO_ROOT), "ls-files", "-s", "bin/xflux")
    if result.returncode != 0 or not result.stdout.strip():
        pytest.skip("bin/xflux not yet committed — skipping git mode check")

    mode = result.stdout.strip().split()[0]
    assert mode == "100755", (
        f"bin/xflux git mode is {mode!r}; expected 100755 (executable). "
        "Fix with: git update-index --chmod=+x bin/xflux"
    )
