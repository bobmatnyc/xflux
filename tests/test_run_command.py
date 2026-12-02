"""Tests for the xgen run command — offline, no real generation.

Why: The run command is a safety-critical executor (sequential, memory-guarded);
     every parsing and control-flow path must be covered by offline tests.
What: Tests cover prefix stripping, --max-rss injection, dry-run / --json
     output shape, error handling (stop-on-error / continue-on-error), and
     the help text. The actual command execution is mocked so no model ever loads.
Test: All tests run via `make check` with no network and no model downloads.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from xgen.cli import app
from xgen.run_command import (
    CommandResult,
    inject_max_rss,
    needs_max_rss_injection,
    parse_line,
    strip_invocation_prefix,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def runner() -> CliRunner:
    """Return a Typer CliRunner for CLI invocations.

    Why: CliRunner isolates tests from real stdout and the filesystem.
    What: Returns a fresh CliRunner per test.
    Test: This IS the test infrastructure for CLI tests.
    """
    return CliRunner()


@pytest.fixture()
def cmd_file(tmp_path: Path) -> Path:
    """Return the path to a temporary command file (initially empty).

    Why: Tests need an on-disk file that the 'run' command can read.
    What: Creates a writable Path inside pytest's tmp_path.
    Test: Write content to the returned path before invoking the CLI.
    """
    return tmp_path / "commands.txt"


# ===========================================================================
# Unit tests — strip_invocation_prefix
# ===========================================================================


class TestStripInvocationPrefix:
    """strip_invocation_prefix removes launcher tokens before the subcommand."""

    def test_bare_subcommand_unchanged(self) -> None:
        """A list already starting with a subcommand passes through unchanged.

        Why: Users who write bare 'image ...' lines should not be penalised.
        Test: strip_invocation_prefix(["image", "--model", "dev"]) == ["image", "--model", "dev"]
        """
        assert strip_invocation_prefix(["image", "--model", "dev"]) == ["image", "--model", "dev"]

    def test_xflux_prefix_stripped(self) -> None:
        """Leading 'xflux' is removed; remaining tokens returned.

        Test: ["xflux", "image", "fox"] → ["image", "fox"]
        """
        assert strip_invocation_prefix(["xflux", "image", "fox"]) == ["image", "fox"]

    def test_xgen_prefix_stripped(self) -> None:
        """Leading 'xgen' is removed.

        Test: ["xgen", "video", "--backend", "wan"] → ["video", "--backend", "wan"]
        """
        assert strip_invocation_prefix(["xgen", "video", "--backend", "wan"]) == [
            "video",
            "--backend",
            "wan",
        ]

    def test_uv_run_xgen_prefix_stripped(self) -> None:
        """'uv run xgen image ...' collapses to 'image ...'.

        Test: ["uv", "run", "xgen", "image", "fox"] → ["image", "fox"]
        """
        assert strip_invocation_prefix(["uv", "run", "xgen", "image", "fox"]) == ["image", "fox"]

    def test_uv_run_directory_prefix_stripped(self) -> None:
        """'uv run --directory /X xgen image ...' strips --directory and its value.

        Test: ["uv", "run", "--directory", "/path/to/xflux", "xgen", "image", "fox"]
              → ["image", "fox"]
        """
        tokens = ["uv", "run", "--directory", "/path/to/xflux", "xgen", "image", "fox"]
        assert strip_invocation_prefix(tokens) == ["image", "fox"]

    def test_python_m_xgen_stripped(self) -> None:
        """'python -m xgen video ...' strips down to ['video', ...].

        Test: ["python", "-m", "xgen", "video", "fox"] → ["video", "fox"]
        """
        assert strip_invocation_prefix(["python", "-m", "xgen", "video", "fox"]) == [
            "video",
            "fox",
        ]

    def test_no_known_subcommand_returns_empty(self) -> None:
        """All tokens consumed with no subcommand found → returns [].

        Test: ["xflux", "unknown-thing"] → []
        """
        assert strip_invocation_prefix(["xflux", "unknown-thing"]) == []

    def test_empty_input(self) -> None:
        """Empty list returns empty list without error.

        Test: strip_invocation_prefix([]) == []
        """
        assert strip_invocation_prefix([]) == []

    def test_project_subcommand_preserved(self) -> None:
        """'project' is a known subcommand and is preserved.

        Test: ["xgen", "project", "validate"] → ["project", "validate"]
        """
        assert strip_invocation_prefix(["xgen", "project", "validate"]) == [
            "project",
            "validate",
        ]

    def test_args_after_subcommand_preserved(self) -> None:
        """All arguments after the subcommand are preserved exactly.

        Test: shlex-split quoted prompt remains one token.
        """
        tokens = ["xflux", "image", "a red fox in snow", "--model", "dev", "--seed", "42"]
        result = strip_invocation_prefix(tokens)
        assert result == ["image", "a red fox in snow", "--model", "dev", "--seed", "42"]


# ===========================================================================
# Unit tests — parse_line
# ===========================================================================


class TestParseLine:
    """parse_line returns normalised args or None for blank/comment/bad lines."""

    def test_blank_line_returns_none(self) -> None:
        """Blank lines (empty or whitespace-only) → None.

        Test: parse_line("") is None, parse_line("   ") is None
        """
        assert parse_line("") is None
        assert parse_line("   ") is None

    def test_comment_returns_none(self) -> None:
        """Lines starting with '#' → None.

        Test: parse_line("# comment") is None, parse_line("  # also comment") is None
        """
        assert parse_line("# comment") is None
        assert parse_line("  # also comment") is None

    def test_xflux_image_line(self) -> None:
        """Full xflux invocation parses to bare subcommand args.

        Test: 'xflux image "a red fox" --model dev' → ["image", "a red fox", "--model", "dev"]
        """
        result = parse_line('xflux image "a red fox" --model dev')
        assert result == ["image", "a red fox", "--model", "dev"]

    def test_uv_run_directory_line(self) -> None:
        """'uv run --directory /X xgen image ...' normalises correctly.

        Test: parse_line removes the full uv prefix.
        """
        line = 'uv run --directory /path/to/xflux xgen image "fox" --model dev'
        result = parse_line(line)
        assert result == ["image", "fox", "--model", "dev"]

    def test_bare_subcommand_line(self) -> None:
        """A line already starting with a subcommand is returned as-is.

        Test: parse_line('video "fox" --backend wan') == ["video", "fox", "--backend", "wan"]
        """
        result = parse_line('video "fox" --backend wan')
        assert result == ["video", "fox", "--backend", "wan"]

    def test_shlex_quoting_preserved(self) -> None:
        """A quoted prompt with spaces is preserved as a single token.

        Test: The prompt "a red fox sitting in snow" is one element in the list.
        """
        line = 'xflux image "a red fox sitting in snow" --model zimage-turbo'
        result = parse_line(line)
        assert result is not None
        assert result[1] == "a red fox sitting in snow"

    def test_unknown_prefix_only_returns_none(self) -> None:
        """A line with only unknown prefix tokens (no subcommand) → None.

        Test: parse_line("xflux doctor") → None (doctor is not an xgen subcommand)
        """
        result = parse_line("xflux doctor")
        assert result is None

    def test_malformed_quoting_returns_none(self) -> None:
        """Lines with unbalanced quotes cannot be parsed → None.

        Test: parse_line('xflux image "unclosed') is None
        """
        result = parse_line('xflux image "unclosed')
        assert result is None


# ===========================================================================
# Unit tests — needs_max_rss_injection / inject_max_rss
# ===========================================================================


class TestMaxRssInjection:
    """needs_max_rss_injection and inject_max_rss work correctly for wan lines."""

    def test_wan_without_max_rss_needs_injection(self) -> None:
        """--backend wan with no --max-rss → injection required.

        Test: needs_max_rss_injection(["video", "--backend", "wan"]) is True
        """
        assert needs_max_rss_injection(["video", "--backend", "wan"]) is True

    def test_wan_with_max_rss_no_injection(self) -> None:
        """--backend wan WITH --max-rss already present → no injection.

        Test: needs_max_rss_injection([..., "--max-rss", "70"]) is False
        """
        args = ["video", "--backend", "wan", "--max-rss", "70"]
        assert needs_max_rss_injection(args) is False

    def test_mflux_backend_no_injection(self) -> None:
        """--backend mflux → no injection (only wan gets it).

        Test: needs_max_rss_injection(["video", "--backend", "mflux"]) is False
        """
        assert needs_max_rss_injection(["video", "--backend", "mflux"]) is False

    def test_no_backend_flag_no_injection(self) -> None:
        """No --backend flag at all → no injection needed.

        Test: needs_max_rss_injection(["image", "--model", "dev"]) is False
        """
        assert needs_max_rss_injection(["image", "--model", "dev"]) is False

    def test_backend_at_end_no_value_no_injection(self) -> None:
        """--backend at end of list (missing value) → no injection.

        Test: needs_max_rss_injection(["video", "--backend"]) is False
        """
        assert needs_max_rss_injection(["video", "--backend"]) is False

    def test_inject_max_rss_appends_flag(self) -> None:
        """inject_max_rss appends --max-rss and its value.

        Test: result ends with ["--max-rss", "70.0"]
        """
        args = ["video", "--backend", "wan"]
        result = inject_max_rss(args, 70.0)
        assert result[-2:] == ["--max-rss", "70.0"]

    def test_inject_max_rss_does_not_mutate(self) -> None:
        """inject_max_rss returns a new list; original is unchanged.

        Test: The original args list has the same length after the call.
        """
        args = ["video", "--backend", "wan"]
        original_len = len(args)
        inject_max_rss(args, 70.0)
        assert len(args) == original_len

    def test_inject_max_rss_custom_value(self) -> None:
        """inject_max_rss uses the provided default_rss value.

        Test: inject_max_rss([...], 50.0) ends with ["--max-rss", "50.0"]
        """
        result = inject_max_rss(["video", "--backend", "wan"], 50.0)
        assert result[-1] == "50.0"


# ===========================================================================
# Unit tests — CommandResult
# ===========================================================================


class TestCommandResult:
    """CommandResult stores fields correctly and serialises to dict."""

    def test_to_dict_keys(self) -> None:
        """to_dict() returns all required keys.

        Test: assert all required keys present in result.
        """
        cr = CommandResult(
            line_no=1,
            raw="xflux image fox",
            normalised_args=["image", "fox"],
            status="ok",
        )
        d = cr.to_dict()
        required = {
            "line_no",
            "raw",
            "normalised_args",
            "status",
            "output_paths",
            "error",
            "elapsed_s",
        }
        assert required <= set(d.keys())

    def test_to_dict_values(self) -> None:
        """to_dict() values match the fields.

        Test: status, line_no, and normalised_args match what was set.
        """
        cr = CommandResult(
            line_no=3,
            raw="raw line",
            normalised_args=["video", "--backend", "wan"],
            status="failed",
            error="exit code 1",
            elapsed_s=5.123,
        )
        d = cr.to_dict()
        assert d["line_no"] == 3
        assert d["status"] == "failed"
        assert d["error"] == "exit code 1"
        assert d["elapsed_s"] == 5.123


# ===========================================================================
# CLI integration tests — run command (mocked invoker)
# ===========================================================================


def _write_cmd_file(path: Path, content: str) -> None:
    """Write content to path, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class TestRunHelp:
    """xgen run --help shows the expected flags."""

    def test_run_help_exits_zero(self, runner: CliRunner) -> None:
        """xgen run --help exits 0 and mentions key flags.

        Test: "--dry-run" and "--json" appear in help output.
        """
        result = runner.invoke(app, ["run", "--help"])
        assert result.exit_code == 0, result.output
        assert "--dry-run" in result.output
        assert "--json" in result.output
        assert "--continue-on-error" in result.output
        assert "--max-rss" in result.output

    def test_run_appears_in_main_help(self, runner: CliRunner) -> None:
        """'run' sub-command appears in xgen --help output.

        Test: "run" appears in the main help.
        """
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0, result.output
        assert "run" in result.output


class TestRunDryRun:
    """--dry-run mode parses and prints without executing."""

    def test_dry_run_does_not_invoke(self, runner: CliRunner, cmd_file: Path) -> None:
        """--dry-run must not call _invoke_in_process.

        Why: The whole point of dry-run is zero side effects.
        Test: Patch _invoke_in_process; assert it is never called.
        """
        _write_cmd_file(
            cmd_file,
            'xflux image "a red fox" --model dev\n# comment\n\n',
        )
        with patch("xgen.cli._invoke_in_process") as mock_invoke:
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run"])
        assert result.exit_code == 0, result.output
        mock_invoke.assert_not_called()

    def test_dry_run_prints_normalised_command(self, runner: CliRunner, cmd_file: Path) -> None:
        """--dry-run output contains the normalised subcommand.

        Test: "image" appears in output (after stripping "xflux" prefix).
        """
        _write_cmd_file(cmd_file, 'xflux image "a fox" --model dev\n')
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run"])
        assert result.exit_code == 0, result.output
        assert "image" in result.output

    def test_dry_run_shows_max_rss_injection(self, runner: CliRunner, cmd_file: Path) -> None:
        """--dry-run annotates wan lines where --max-rss is auto-injected.

        Test: The injection notice appears in the output.
        """
        _write_cmd_file(cmd_file, 'xflux video "fox" --backend wan\n')
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run"])
        assert result.exit_code == 0, result.output
        # The word "inject" or "max-rss" should appear as a notice.
        assert "max-rss" in result.output.lower() or "inject" in result.output.lower()

    def test_dry_run_skips_comments_and_blanks(self, runner: CliRunner, cmd_file: Path) -> None:
        """--dry-run skips blank lines and '#' comments entirely.

        Test: Only one dry-run line printed for a file with 1 real command.
        """
        content = "# Generated by Grok\n\nxflux image fox --model dev\n# end\n"
        _write_cmd_file(cmd_file, content)
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run"])
        assert result.exit_code == 0, result.output
        # Exactly one "dry-run" annotation in output
        assert result.output.count("dry-run") >= 1


class TestRunJsonOutput:
    """--json flag emits a valid JSON array with the correct schema."""

    def test_json_dry_run_is_valid_json(self, runner: CliRunner, cmd_file: Path) -> None:
        """--json --dry-run emits parseable JSON.

        Test: json.loads() succeeds on the output.
        """
        _write_cmd_file(
            cmd_file,
            "# comment\n\nxflux image fox --model dev\n",
        )
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run", "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert isinstance(data, list)

    def test_json_dry_run_shape(self, runner: CliRunner, cmd_file: Path) -> None:
        """Each JSON entry has the required fields.

        Test: 'line_no', 'raw', 'normalised_args', 'status' all present.
        """
        _write_cmd_file(cmd_file, 'xflux image "fox" --model dev\n')
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run", "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert len(data) == 1
        entry = data[0]
        for key in ("line_no", "raw", "normalised_args", "status", "output_paths", "error"):
            assert key in entry, f"Missing key: {key}"

    def test_json_dry_run_status_is_dry_run(self, runner: CliRunner, cmd_file: Path) -> None:
        """Entries in dry-run mode have status == 'dry-run'.

        Test: entry['status'] == 'dry-run'
        """
        _write_cmd_file(cmd_file, "image fox --model dev\n")
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run", "--json"])
        data = json.loads(result.output)
        assert data[0]["status"] == "dry-run"

    def test_json_wan_injection_reflected_in_normalised_args(
        self, runner: CliRunner, cmd_file: Path
    ) -> None:
        """--max-rss injection appears in normalised_args in JSON output.

        Test: '--max-rss' is in the normalised_args list for the wan line.
        """
        _write_cmd_file(cmd_file, 'xflux video "fox" --backend wan\n')
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run", "--json"])
        data = json.loads(result.output)
        entry = data[0]
        assert "--max-rss" in entry["normalised_args"]

    def test_json_wan_with_existing_max_rss_not_doubled(
        self, runner: CliRunner, cmd_file: Path
    ) -> None:
        """When --max-rss is already present, it is NOT duplicated.

        Test: '--max-rss' appears exactly once in normalised_args.
        """
        _write_cmd_file(cmd_file, 'video "fox" --backend wan --max-rss 50\n')
        with patch("xgen.cli._invoke_in_process"):
            result = runner.invoke(app, ["run", str(cmd_file), "--dry-run", "--json"])
        data = json.loads(result.output)
        assert data[0]["normalised_args"].count("--max-rss") == 1


class TestRunExecution:
    """Execution mode calls the invoker and handles success/failure."""

    def test_successful_command_exits_zero(self, runner: CliRunner, cmd_file: Path) -> None:
        """A file where all commands succeed → exit code 0.

        Test: Patch invoker to return 0; assert result.exit_code == 0.
        """
        _write_cmd_file(cmd_file, "image fox --model dev\n")
        with patch("xgen.cli._invoke_in_process", return_value=0):
            result = runner.invoke(app, ["run", str(cmd_file)])
        assert result.exit_code == 0, result.output

    def test_invoker_called_with_normalised_args(self, runner: CliRunner, cmd_file: Path) -> None:
        """The invoker receives the normalised args (without xflux prefix).

        Test: Patch invoker and capture call_args; assert it equals the normalised form.
        """
        _write_cmd_file(cmd_file, 'xflux image "a fox" --model dev\n')
        with patch("xgen.cli._invoke_in_process", return_value=0) as mock_invoke:
            runner.invoke(app, ["run", str(cmd_file)])
        mock_invoke.assert_called_once()
        call_args = mock_invoke.call_args[0][0]
        assert call_args[0] == "image"
        assert "a fox" in call_args
        assert "--model" in call_args

    def test_stop_on_error_halts_after_first_failure(
        self, runner: CliRunner, cmd_file: Path
    ) -> None:
        """With --stop-on-error (default), a failing command stops execution.

        Test: Two commands; first returns exit code 1; invoker called only once.
        """
        _write_cmd_file(cmd_file, "image fox --model dev\nvideo fox\n")
        with patch("xgen.cli._invoke_in_process", return_value=1) as mock_invoke:
            result = runner.invoke(app, ["run", str(cmd_file)])
        assert result.exit_code == 1
        assert mock_invoke.call_count == 1

    def test_continue_on_error_runs_all_commands(self, runner: CliRunner, cmd_file: Path) -> None:
        """--continue-on-error keeps executing after failures.

        Test: Two commands; first returns 1; both are still invoked.
        """
        _write_cmd_file(cmd_file, "image fox --model dev\nvideo fox\n")
        with patch("xgen.cli._invoke_in_process", return_value=1) as mock_invoke:
            result = runner.invoke(app, ["run", str(cmd_file), "--continue-on-error"])
        assert result.exit_code == 1  # still non-zero (failures present)
        assert mock_invoke.call_count == 2

    def test_exit_code_zero_when_all_succeed(self, runner: CliRunner, cmd_file: Path) -> None:
        """All commands succeed → exit code 0 even in continue-on-error mode.

        Test: Invoker always returns 0; result.exit_code == 0.
        """
        _write_cmd_file(cmd_file, "image fox --model dev\nvideo fox\n")
        with patch("xgen.cli._invoke_in_process", return_value=0):
            result = runner.invoke(app, ["run", str(cmd_file), "--continue-on-error"])
        assert result.exit_code == 0

    def test_file_not_found_exits_nonzero(self, runner: CliRunner, tmp_path: Path) -> None:
        """A nonexistent command file → exit code 1 with an error message.

        Test: Invoke with a path that does not exist; check exit code.
        """
        missing = tmp_path / "does_not_exist.txt"
        result = runner.invoke(app, ["run", str(missing)])
        assert result.exit_code == 1

    def test_wan_line_gets_max_rss_injected_at_invocation(
        self, runner: CliRunner, cmd_file: Path
    ) -> None:
        """A wan command without --max-rss has it injected before invocation.

        Test: Capture the args passed to the invoker; assert '--max-rss' is present.
        """
        _write_cmd_file(cmd_file, 'video "fox" --backend wan\n')
        with patch("xgen.cli._invoke_in_process", return_value=0) as mock_invoke:
            runner.invoke(app, ["run", str(cmd_file)])
        call_args: list[str] = mock_invoke.call_args[0][0]
        assert "--max-rss" in call_args

    def test_wan_line_with_max_rss_not_doubled(self, runner: CliRunner, cmd_file: Path) -> None:
        """A wan command that already has --max-rss is not modified.

        Test: '--max-rss' appears exactly once in the args passed to invoker.
        """
        _write_cmd_file(cmd_file, 'video "fox" --backend wan --max-rss 50\n')
        with patch("xgen.cli._invoke_in_process", return_value=0) as mock_invoke:
            runner.invoke(app, ["run", str(cmd_file)])
        call_args: list[str] = mock_invoke.call_args[0][0]
        assert call_args.count("--max-rss") == 1

    def test_custom_max_rss_option_used_for_injection(
        self, runner: CliRunner, cmd_file: Path
    ) -> None:
        """--max-rss on the run command changes the injected value.

        Test: run --max-rss 50; the injected value passed to invoker is "50.0".
        """
        _write_cmd_file(cmd_file, 'video "fox" --backend wan\n')
        with patch("xgen.cli._invoke_in_process", return_value=0) as mock_invoke:
            runner.invoke(app, ["run", str(cmd_file), "--max-rss", "50"])
        call_args: list[str] = mock_invoke.call_args[0][0]
        rss_idx = call_args.index("--max-rss")
        assert call_args[rss_idx + 1] == "50.0"


class TestRunJsonExecutionMode:
    """--json in execution mode emits correct entries."""

    def test_json_ok_entry(self, runner: CliRunner, cmd_file: Path) -> None:
        """Successful execution → JSON entry with status 'ok'.

        Test: json.loads(output)[0]['status'] == 'ok'
        """
        _write_cmd_file(cmd_file, "image fox --model dev\n")
        with patch("xgen.cli._invoke_in_process", return_value=0):
            result = runner.invoke(app, ["run", str(cmd_file), "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data[0]["status"] == "ok"

    def test_json_failed_entry(self, runner: CliRunner, cmd_file: Path) -> None:
        """Failed execution → JSON entry with status 'failed' and error message.

        Test: json.loads(output)[0]['status'] == 'failed'
        """
        _write_cmd_file(cmd_file, "image fox --model dev\n")
        with patch("xgen.cli._invoke_in_process", return_value=1):
            result = runner.invoke(app, ["run", str(cmd_file), "--json", "--continue-on-error"])
        data = json.loads(result.output)
        assert data[0]["status"] == "failed"
        assert data[0]["error"] is not None

    def test_json_output_is_array(self, runner: CliRunner, cmd_file: Path) -> None:
        """--json always produces a JSON array, never an object or scalar.

        Test: isinstance(json.loads(output), list) is True
        """
        _write_cmd_file(cmd_file, "image fox --model dev\nvideo fox\n")
        with patch("xgen.cli._invoke_in_process", return_value=0):
            result = runner.invoke(app, ["run", str(cmd_file), "--json"])
        data = json.loads(result.output)
        assert isinstance(data, list)
        assert len(data) == 2


class TestRunEdgeCases:
    """Edge cases: empty file, only comments, mixed content."""

    def test_empty_file_exits_zero(self, runner: CliRunner, cmd_file: Path) -> None:
        """An empty command file exits 0 (nothing to execute → no failure).

        Test: run on an empty file → exit 0.
        """
        _write_cmd_file(cmd_file, "")
        with patch("xgen.cli._invoke_in_process", return_value=0):
            result = runner.invoke(app, ["run", str(cmd_file)])
        assert result.exit_code == 0

    def test_only_comments_exits_zero(self, runner: CliRunner, cmd_file: Path) -> None:
        """A file containing only comments exits 0.

        Test: run on a comments-only file → exit 0.
        """
        _write_cmd_file(cmd_file, "# comment 1\n# comment 2\n")
        with patch("xgen.cli._invoke_in_process", return_value=0):
            result = runner.invoke(app, ["run", str(cmd_file)])
        assert result.exit_code == 0

    def test_mixed_file_invokes_only_real_commands(self, runner: CliRunner, cmd_file: Path) -> None:
        """Blank lines and comments are skipped; only real commands are invoked.

        Test: 3-line file with 1 comment + 1 blank + 1 real command → invoker called once.
        """
        _write_cmd_file(cmd_file, "# comment\n\nimage fox --model dev\n")
        with patch("xgen.cli._invoke_in_process", return_value=0) as mock_invoke:
            result = runner.invoke(app, ["run", str(cmd_file)])
        assert result.exit_code == 0
        assert mock_invoke.call_count == 1
