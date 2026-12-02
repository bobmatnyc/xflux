"""GET /v1/output/status — is the configured output directory writable right now?

Why: The output root is often on an external volume (`/Volumes/<name>/...`).
     Every other check of that volume happens at job-submission time, which means
     the user learns the disk is missing only after choosing a model, writing a
     prompt and pressing the button. The maintainer's instruction was "for volume
     access, just alert if not available" — an alert has to come first, so
     something has to be askable. This is that something: one cheap call the
     Lightbox pages make on load, on focus, and on a slow interval.
What: Defines the output router. The check itself is
     `xgen.output_guard.ensure_output_dir_writable` — deliberately the SAME
     function job submission calls, so the banner and the submit path can never
     disagree about whether the volume is usable, and so the branch accuracy won
     in #118 is inherited rather than reimplemented. The guard creates
     nothing, which is what makes it safe to call purely to ask.
Test: tests/test_output_status_api.py.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from xgen.api.deps import BoundedBodyRoute, get_config
from xgen.api.schemas import OutputStatusResponse
from xgen.config import AppConfig
from xgen.output_guard import OutputDirError, ensure_output_dir_writable

#: BoundedBodyRoute caps every JSON body FastAPI buffers before dependencies run.
router = APIRouter(route_class=BoundedBodyRoute)

#: `reason` when the directory is usable. Not an OutputDirReason member — those
#: enumerate failures — but it shares the field so a client reads one place.
_REASON_OK = "ok"


@router.get("/v1/output/status", response_model=OutputStatusResponse)  # type: ignore[misc, unused-ignore]
def get_output_status(cfg: AppConfig = Depends(get_config)) -> OutputStatusResponse:
    """Report whether the configured output directory can be written to.

    Why: Lets the UI alert on an unmounted output volume BEFORE the user sets up a
         job, and lets it clear the alert by itself once the volume comes back.
    What: Resolves the same two paths the rest of the app uses — the dated
         directory a job would write into (`get_output_dir`) and the configured
         root the Settings page edits (`_resolve_output_base`) — and runs the
         pre-flight guard against the former. A failure is reported as data
         (HTTP 200, `available: false`), not as an error status: the server is
         answering correctly, and a 5xx here would be indistinguishable from the
         server itself being down, which is a different banner.
         Cost is one `os.stat` plus one create-and-unlink probe on the happy path;
         the `/sbin/mount` subprocess only runs when a `/Volumes` path is already
         failing. Nothing is created — see `ensure_output_dir_writable`.
    Test: GET /v1/output/status -> 200 available=true/reason="ok" on a writable
         root; available=false/reason="unmounted" with the guard's own message on
         an absent volume (tests/test_output_status_api.py).
    """
    root = cfg._resolve_output_base()
    path = cfg.get_output_dir("images")
    try:
        ensure_output_dir_writable(path)
    except OutputDirError as exc:
        return OutputStatusResponse(
            available=False,
            reason=str(exc.reason),
            path=str(path),
            root=str(root),
            message=str(exc),
        )
    return OutputStatusResponse(
        available=True, reason=_REASON_OK, path=str(path), root=str(root), message=None
    )
