"""Command-file parser and sequential executor logic for xgen run.

Why: Users generate text files of xgen/xflux command lines (e.g. from Grok)
     and need a safe, sequential executor that handles prefix stripping,
     --max-rss auto-injection for wan, and per-line result tracking.
What: Pure parsing and data module — no Typer imports, no CLI side effects.
     The actual in-process invocation and Typer wiring live in cli.py.
Test: All functions are tested offline in tests/test_run_command.py with no
     real model generation; mock the invoker callable to avoid any generation.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Subcommands that xgen recognises at the top level.
KNOWN_SUBCOMMANDS: frozenset[str] = frozenset({"image", "video", "batch", "project", "run"})

# Launcher-only tokens that are NEVER xgen subcommands: always consumed from
# the prefix. "run" is intentionally absent — it is a valid xgen subcommand
# ("xgen run") but is consumed only when it follows "uv" (see the function).
_ALWAYS_LAUNCHER: frozenset[str] = frozenset({"uv", "xflux", "xgen", "python", "-m"})

# Default --max-rss (GB) injected into wan commands that omit it.
DEFAULT_WAN_MAX_RSS: float = 70.0


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def strip_invocation_prefix(tokens: list[str]) -> list[str]:
    """Remove leading launcher tokens to expose the bare xgen subcommand.

    Why: Command files written by Grok or users include the full invocation
         form (e.g. "xflux image ...", "uv run --directory /X xgen video ...").
         We need the bare subcommand + args to pass to the in-process invoker.
    What: Consumes tokens that are part of the launcher invocation:
         - "uv", "xflux", "xgen", "python", "-m" are always launcher tokens.
         - After "uv", the literal "run" is also consumed (it is part of the
           uv CLI, not an xgen subcommand — xgen's own "run" is preserved
           when it follows any token other than "uv").
         - After "uv run", "--directory <path>" is consumed as a pair.
         Stops at the first non-launcher token. Validates that result[0] is
         a known xgen subcommand; returns [] if no subcommand survives.
    Test: strip_invocation_prefix(["xflux", "image", "--model", "dev"])
              == ["image", "--model", "dev"]
          strip_invocation_prefix(["uv", "run", "--directory", "/X", "xgen", "image"])
              == ["image"]
          strip_invocation_prefix(["uv", "run", "xgen", "image", "fox"])
              == ["image", "fox"]
          strip_invocation_prefix(["xflux", "run", "commands.txt"])
              == ["run", "commands.txt"]
          strip_invocation_prefix(["image", "--model", "dev"])
              == ["image", "--model", "dev"]
          strip_invocation_prefix(["python", "-m", "xgen", "video", "fox"])
              == ["video", "fox"]
    """
    result = list(tokens)
    while result:
        tok = result[0]
        if tok not in _ALWAYS_LAUNCHER:
            break
        result.pop(0)  # consume the launcher token

        # "uv" is special: consume the literal "run" and optional "--directory <path>".
        if tok == "uv":
            if result and result[0] == "run":
                result.pop(0)  # consume "run"
                if result and result[0] == "--directory":
                    result.pop(0)  # consume "--directory"
                    if result:
                        result.pop(0)  # consume the path value

    # Validate: result must start with a known xgen subcommand.
    if not result or result[0] not in KNOWN_SUBCOMMANDS:
        return []
    return result


def parse_line(line: str) -> list[str] | None:
    """Parse one command-file line into normalised xgen args, or None to skip.

    Why: Each line may be blank, a comment, or a command in various invocation
         forms. Centralising the parse logic keeps cli.py clean.
    What: Strips whitespace; returns None for blank lines and '#'-prefixed
         comments. Otherwise splits with shlex.split (preserving quoted strings
         with embedded spaces) and applies strip_invocation_prefix. Returns None
         if no known subcommand survives prefix stripping (misconfigured line).
    Test: parse_line("") is None
          parse_line("  # comment text  ") is None
          parse_line('xflux image "a red fox" --model dev')
              == ["image", "a red fox", "--model", "dev"]
          parse_line('uv run --directory /X xgen video "prompt"')
              == ["video", "prompt"]
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        # Malformed quoting — treat as skipped (log at call site if needed).
        return None
    normalised = strip_invocation_prefix(tokens)
    return normalised if normalised else None


# ---------------------------------------------------------------------------
# --max-rss injection
# ---------------------------------------------------------------------------


def needs_max_rss_injection(args: list[str]) -> bool:
    """Return True when args target the wan backend but omit --max-rss.

    Why: The wan backend can consume unbounded memory; auto-injecting --max-rss
         prevents a runaway render from freezing the machine.
    What: Returns True iff "--backend" is present with an immediate value of
         "wan" AND "--max-rss" is not already present anywhere in args.
    Test: needs_max_rss_injection(["video", "--backend", "wan"]) is True
          needs_max_rss_injection(["video", "--backend", "wan", "--max-rss", "70"]) is False
          needs_max_rss_injection(["video", "--backend", "mflux"]) is False
          needs_max_rss_injection(["image", "--model", "dev"]) is False
    """
    if "--backend" not in args:
        return False
    try:
        idx = args.index("--backend")
    except ValueError:
        return False
    if idx + 1 >= len(args) or args[idx + 1] != "wan":
        return False
    return "--max-rss" not in args


def inject_max_rss(args: list[str], default_rss: float) -> list[str]:
    """Return a new args list with --max-rss appended.

    Why: Modifying the original list would surprise callers; returning a new
         list keeps the function pure and the call site explicit.
    What: Appends ["--max-rss", str(default_rss)] to a copy of args.
    Test: inject_max_rss(["video", "--backend", "wan"], 70.0)
              == ["video", "--backend", "wan", "--max-rss", "70.0"]
    """
    return list(args) + ["--max-rss", str(default_rss)]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class CommandResult:
    """Per-line execution result emitted by the run command.

    Why: Provides a uniform structure for --json output and human-readable
         run logs regardless of whether the command succeeded, failed, or was
         skipped.
    What: Tracks line_no (1-based), the original raw text, the normalised arg
         list (after prefix stripping + optional --max-rss injection), a
         status string, any output paths extracted from captured output, an
         error message when status is "failed", and elapsed wall-clock seconds.
    Test: Construct CommandResult(line_no=1, raw="...", normalised_args=["image", "fox"],
          status="ok"); assert .line_no == 1.
    """

    line_no: int
    raw: str
    normalised_args: list[str]
    status: str  # "ok" | "failed" | "skipped" | "dry-run"
    output_paths: list[str] = field(default_factory=list)
    error: str | None = None
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Serialise to a JSON-safe dict for --json output.

        Why: The json module requires plain dicts; this method avoids the
             overhead of dataclasses.asdict and uses exactly the field names
             defined in the public spec.
        What: Returns a flat dict with all public fields.
        Test: CommandResult(1, "raw", ["image"], "ok").to_dict()["status"] == "ok"
        """
        return {
            "line_no": self.line_no,
            "raw": self.raw,
            "normalised_args": self.normalised_args,
            "status": self.status,
            "output_paths": self.output_paths,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 3),
        }
