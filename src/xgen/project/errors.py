"""Error code catalogue and exception types for the xgen project pipeline.

Why: Stable, documented error codes let agents branch on specific failures
     without parsing human-readable messages. Each code maps to a unique
     non-zero process exit code so shell scripts and agent loops can take
     precise recovery actions.
What: Defines ErrorCode (str Enum), ValidationIssue (structured per-error
     detail), ProjectError (exception with code + issues), and EXIT_CODES
     mapping each code to an integer exit code.
Test: Instantiate ProjectError(ErrorCode.E_NO_PROJECT, "msg"); assert
     err.exit_code == 2. Call err.to_dict(); assert result["ok"] is False.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    """Stable string error codes for the narrative pipeline.

    Why: String enum means codes appear directly in --json output as plain
         strings (no extra serialization) and agents compare via literal equality.
    What: Each member value equals the member name, e.g.
         ErrorCode.E_NO_PROJECT == "E_NO_PROJECT" evaluates to True.
    Test: assert ErrorCode.E_NO_PROJECT == "E_NO_PROJECT".
         assert ErrorCode.E_NO_PROJECT.value == "E_NO_PROJECT".
    """

    E_NO_PROJECT = "E_NO_PROJECT"
    E_MANIFEST_NOT_FOUND = "E_MANIFEST_NOT_FOUND"
    E_MANIFEST_INVALID = "E_MANIFEST_INVALID"
    E_SCHEMA_VERSION = "E_SCHEMA_VERSION"
    E_DUPLICATE_ID = "E_DUPLICATE_ID"
    E_SHOT_UNKNOWN = "E_SHOT_UNKNOWN"
    E_SCENE_UNKNOWN = "E_SCENE_UNKNOWN"
    E_CHARACTER_UNKNOWN = "E_CHARACTER_UNKNOWN"
    E_REF_MISSING = "E_REF_MISSING"
    E_FRAMES_INVALID = "E_FRAMES_INVALID"
    E_DIM_INVALID = "E_DIM_INVALID"
    E_BACKEND_UNAVAILABLE = "E_BACKEND_UNAVAILABLE"
    E_STILL_MISSING = "E_STILL_MISSING"
    E_FFMPEG_MISSING = "E_FFMPEG_MISSING"
    E_RENDER_FAILED = "E_RENDER_FAILED"
    E_RSS_EXCEEDED = "E_RSS_EXCEEDED"
    E_NOT_FOUND = "E_NOT_FOUND"
    E_NOT_IMPLEMENTED = "E_NOT_IMPLEMENTED"
    # Phase 1b — character variants
    E_VARIANT_UNKNOWN = "E_VARIANT_UNKNOWN"
    E_VARIANT_EXISTS = "E_VARIANT_EXISTS"
    E_VARIANT_CYCLE = "E_VARIANT_CYCLE"
    E_CANDIDATE_NOT_FOUND = "E_CANDIDATE_NOT_FOUND"
    # Phase 1b — camera
    E_MOVE_INVALID = "E_MOVE_INVALID"
    # Phase 3 — clip assembly
    E_CLIP_MISSING = "E_CLIP_MISSING"
    # Phase 3.5 — interpolate motion tier
    E_INTERP_BACKEND_UNAVAILABLE = "E_INTERP_BACKEND_UNAVAILABLE"


#: Process exit code per error category (groups similar severity together).
EXIT_CODES: dict[ErrorCode, int] = {
    ErrorCode.E_NO_PROJECT: 2,
    ErrorCode.E_MANIFEST_NOT_FOUND: 2,
    ErrorCode.E_MANIFEST_INVALID: 3,
    ErrorCode.E_SCHEMA_VERSION: 3,
    ErrorCode.E_DUPLICATE_ID: 3,
    ErrorCode.E_SHOT_UNKNOWN: 3,
    ErrorCode.E_SCENE_UNKNOWN: 3,
    ErrorCode.E_CHARACTER_UNKNOWN: 3,
    ErrorCode.E_REF_MISSING: 4,
    ErrorCode.E_FRAMES_INVALID: 3,
    ErrorCode.E_DIM_INVALID: 3,
    ErrorCode.E_BACKEND_UNAVAILABLE: 5,
    ErrorCode.E_STILL_MISSING: 5,
    ErrorCode.E_FFMPEG_MISSING: 5,
    ErrorCode.E_RENDER_FAILED: 6,
    ErrorCode.E_RSS_EXCEEDED: 6,
    ErrorCode.E_NOT_FOUND: 4,
    ErrorCode.E_NOT_IMPLEMENTED: 10,
    ErrorCode.E_VARIANT_UNKNOWN: 3,
    ErrorCode.E_VARIANT_EXISTS: 3,
    ErrorCode.E_VARIANT_CYCLE: 3,
    ErrorCode.E_CANDIDATE_NOT_FOUND: 4,
    ErrorCode.E_MOVE_INVALID: 3,
    ErrorCode.E_CLIP_MISSING: 5,
    ErrorCode.E_INTERP_BACKEND_UNAVAILABLE: 5,
}


@dataclass
class ValidationIssue:
    """A single validation problem with a stable code, message, and manifest path.

    Why: Structured so --json mode emits an array of typed error objects that
         agents iterate over without parsing free-form strings.
    What: Holds (code, message, path) where path is the dot-separated manifest
         location (e.g. "storyboard[0].scene") for field-level errors.
         details carries extra key-value context (e.g. the offending value).
    Test: Instantiate with code=ErrorCode.E_REF_MISSING, message="...", path="...";
         assert issue.code == ErrorCode.E_REF_MISSING.
         Call to_dict(); assert result["code"] == "E_REF_MISSING".
    """

    code: ErrorCode
    message: str
    path: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict for --json error output.

        Why: Consistent shape across all validation errors for agent consumption.
        What: Returns {"code": str, "message": str, "path": str, ["details": {}]}.
        Test: Call to_dict(); assert result["code"] == self.code.value.
        """
        result: dict[str, Any] = {
            "code": self.code.value,
            "message": self.message,
            "path": self.path,
        }
        if self.details:
            result["details"] = self.details
        return result


class ProjectError(Exception):
    """Pipeline failure with a stable error code and optional per-issue detail.

    Why: Carries a machine-readable code so the CLI can emit structured JSON
         errors and set the correct exit code without string matching.
    What: Wraps a primary ErrorCode + human message + optional list of
         ValidationIssues for multi-error commands like validate.
    Test: raise ProjectError(ErrorCode.E_NO_PROJECT, "no manifest found") and
         catch it; assert err.code == ErrorCode.E_NO_PROJECT and
         err.exit_code == 2. Call to_dict(); assert result["ok"] is False.
    """

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        issues: list[ValidationIssue] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.issues: list[ValidationIssue] = issues or []
        self.details: dict[str, Any] = details or {}

    @property
    def exit_code(self) -> int:
        """Return the process exit code for this error code.

        Why: Lets the CLI call raise typer.Exit(err.exit_code) directly.
        What: Looks up EXIT_CODES[self.code]; defaults to 1 if not found.
        Test: ProjectError(ErrorCode.E_NO_PROJECT, "").exit_code == 2.
        """
        return EXIT_CODES.get(self.code, 1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict for --json error output.

        Why: Consistent error envelope across all commands.
        What: Returns {ok:false, code, message, [issues], [details]}.
        Test: Call to_dict(); assert result["ok"] is False and "code" in result.
        """
        result: dict[str, Any] = {
            "ok": False,
            "code": self.code.value,
            "message": self.message,
        }
        if self.issues:
            result["issues"] = [i.to_dict() for i in self.issues]
        if self.details:
            result["details"] = self.details
        return result
