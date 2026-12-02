"""Request-body forensics for unexplained 422 "Field required" failures.

Why: Issue #113 — the Improve page intermittently got
     `{"loc":["body","spec"],"msg":"Field required","input":null}` from
     POST /v1/develop even though the only caller in any commit appends `spec`
     to the FormData before `file`. That FastAPI error is emitted identically
     by a multipart body with no `spec` part, a JSON body, an empty body, and a
     body-less POST, so it carries zero information about which of them
     happened — the failure was unreproducible precisely because the server
     threw away every fact that would distinguish them. This module records
     those facts at the ASGI layer and attaches them to the 422, so the next
     occurrence identifies its own cause from the error banner alone (the
     user's only observation channel) without needing devtools open.
What: Two pieces wired together in create_app():
     1. BodyDiagnosticsMiddleware — pure-ASGI middleware that wraps `receive`
        for body-bearing methods, counting the bytes that actually arrived and
        sniffing the multipart part NAMES out of the first 8 KiB. "Names" means
        the `name` parameter of each part's Content-Disposition header and
        nothing else — see RequestBodyStats.part_names() for exactly what that
        does and does not guarantee.
     2. validation_error_handler — replaces FastAPI's default
        RequestValidationError handler. The `detail` payload is byte-identical
        to FastAPI's, so no existing client or test contract changes; when the
        failure is a MISSING BODY FIELD it additionally logs a warning and adds
        a `request_diagnostic` object to the response.
     Together they separate the previously indistinguishable causes:
     `body_stream_read` true with `body_bytes_received == 0` under a multipart
     content-type means the client sent an EMPTY body; a non-zero count with
     `form_part_names` lacking the field means the client really did omit the
     part; `body_stream_read` false with a non-zero `content_length` means
     Starlette did not TREAT the content-type as a form type and so never
     pulled from the stream — `content_type` says which content-type it
     declined. A null `content_type` means the header was stripped in transit.

     One cause that used to land here no longer does: an odd-cased multipart
     body. Such requests are now refused up front with a 415 naming the casing
     (see xgen.api.deps._reject_odd_cased_multipart), so a `body_stream_read:
     false` diagnostic reaching this handler no longer has to be disambiguated
     by reading `content_type` for stray capitals. The underlying Starlette
     behaviour is unchanged and is why that rejection exists: the match is
     CASE-SENSITIVE: `parse_options_header` lowercases the media type only when
     the header carries no parameters, so `MULTIPART/FORM-DATA; boundary=…` is
     compared verbatim against the literal lowercase `multipart/form-data` and
     loses — which, before the 415, made a genuine JSON caller and an odd-cased
     multipart caller produce the same `body_stream_read: false`.
Test: tests/test_develop_api.py::TestRequestDiagnostics.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from fastapi import HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("xgen.api.diagnostics")

#: Key under which BodyDiagnosticsMiddleware stashes its RequestBodyStats on
#: the ASGI scope. The scope dict is shared by reference all the way down to
#: the exception handler, so the handler reads the same object the middleware
#: filled in.
SCOPE_KEY = "xgen_body_stats"

#: How many leading body bytes to retain for multipart part-name sniffing. The
#: `spec` part is appended first and is a few hundred bytes, so 8 KiB always
#: covers every field name even when a multi-megabyte RAW file follows.
SNIFF_LIMIT = 8192

_METHODS_WITH_BODY = frozenset({"POST", "PUT", "PATCH"})

#: Longest part name reproduced verbatim in the diagnostic. A name this long is
#: already pathological, but silently DROPPING it would be worse than clipping
#: it: an absent entry reads as "the client omitted that part", the exact
#: misreading this module exists to prevent. Over-long names are clipped and
#: marked instead (issue #113).
PART_NAME_LIMIT = 128

#: Appended to a part name clipped at PART_NAME_LIMIT, so a clipped name can
#: never be mistaken for the name the client actually sent.
NAME_TRUNCATION_MARKER = "…[truncated]"

_CONTENT_DISPOSITION = b"content-disposition:"

# One `token=value` parameter of a Content-Disposition header, matched at a
# cursor the caller controls (re.match at a position) rather than searched for
# anywhere in the line. That anchoring is the whole defence: a quoted value's
# content cannot contain a bare `"` (the `[^"\\]|\\.` alternation), so the value
# always ends at the first unescaped quote — precisely where a conforming
# multipart parser ends it — and a `name="..."` sequence buried inside a
# filename or a part value can never be mistaken for a parameter of its own.
_CD_PARAM_RE = re.compile(rb'\s*([-\w]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^;]*))')

_BACKSLASH_ESCAPE_RE = re.compile(rb"\\(.)", re.DOTALL)


def _disposition_name(line: bytes) -> str | None:
    """Return the `name` parameter of one Content-Disposition header line.

    Why: The part name is the only field of a multipart body this module is
         allowed to emit, so it must be extracted by parsing rather than by
         pattern-hunting: a free scan for `name="..."` also harvests the text
         inside a hostile `filename="… name="X" …"` or a part's own value.
    What: Walks the header's parameters left to right from each `;`, matching
         each `token=value` at a known cursor, and returns the first parameter
         literally named `name` (case-insensitively). Parameter ORDER does not
         matter: `filename="x"; name="spec"` yields `spec`. Returns None when
         the line declares no `name` parameter.
    Test: tests/test_develop_api.py::TestRequestDiagnostics::
         test_diagnostic_never_leaks_part_values.
    """
    _, separator, params = line.partition(b":")
    if not separator:
        return None
    pos = 0
    end = len(params)
    while pos < end:
        if params[pos : pos + 1] != b";":
            pos += 1
            continue
        pos += 1  # step over the ';' that introduces this parameter
        match = _CD_PARAM_RE.match(params, pos)
        if match is None:
            continue
        pos = match.end()
        if match.group(1).lower() != b"name":
            continue
        quoted, bare = match.group(2), match.group(3)
        raw = quoted if quoted is not None else bare
        return _BACKSLASH_ESCAPE_RE.sub(rb"\1", raw).decode("utf-8", "replace")
    return None


@dataclass
class RequestBodyStats:
    """What actually arrived on the wire for one request body.

    Why: The distinguishing facts (how many bytes arrived, whether the peer
         vanished mid-body, which form parts were present) are visible only
         while the body streams past; by the time validation fails they are
         gone. This is the record kept behind.
    What: A mutable accumulator fed one ASGI `http.request` chunk at a time by
         BodyDiagnosticsMiddleware.
    Test: tests/test_develop_api.py::TestRequestDiagnostics.
    """

    bytes_received: int = 0
    #: Whether the application ever pulled from the body stream. Starlette's
    #: Request.form() returns an EMPTY FormData without reading anything when
    #: the content-type is neither multipart nor urlencoded, so a JSON body
    #: yields bytes_received == 0 even though bytes were waiting on the socket.
    #: Without this flag that case is indistinguishable from a client that
    #: genuinely sent nothing -- the exact ambiguity this module exists to end.
    body_stream_read: bool = False
    sniff: bytes = field(default=b"", repr=False)

    def observe(self, chunk: bytes) -> None:
        """Record one body chunk, retaining at most SNIFF_LIMIT leading bytes."""
        self.bytes_received += len(chunk)
        remaining = SNIFF_LIMIT - len(self.sniff)
        if remaining > 0:
            self.sniff += chunk[:remaining]

    def sniff_truncated(self) -> bool:
        """True when the body outran the sniff window, so part_names() is partial."""
        return self.bytes_received > SNIFF_LIMIT

    def part_names(self) -> list[str]:
        """Return the multipart form part names seen in the sniffed prefix, in order.

        Why: The part list is the fact that separates "the client omitted the
             part" from "no body arrived", but the buffer it is read from holds
             raw body bytes — prompts, instructions, filenames, image data. What
             leaves this method must therefore be bounded by construction, not
             by a pattern that happens to miss the bad cases.
        What: Splits the sniffed prefix on CRLF and considers a line only while
             inside a part's HEADER block, delimited by the body's own multipart
             boundary (taken from the body's first line) and ended by the blank
             line before the part's content. Within such a line, only a
             `Content-Disposition:` header is parsed, and only its `name`
             parameter is returned (see _disposition_name). Names longer than
             PART_NAME_LIMIT are clipped and marked rather than dropped.

             What that rules out: a part VALUE, a `filename`, and any
             `name="..."` text embedded in either — including a value that
             contains a whole fake Content-Disposition line, because a body line
             outside a header block is never parsed.

             What it does NOT rule out, stated plainly: a part value that
             contains a complete, correctly-boundaried part of its own. The
             boundary is what frames a multipart body, so python-multipart
             splits it at exactly those lines too — a name harvested there is a
             name the server itself parsed. That is a framing property of
             multipart, not a gap in this scan.
        Test: tests/test_develop_api.py::TestRequestDiagnostics::
             test_diagnostic_never_leaks_part_values.
        """
        lines = self.sniff.split(b"\r\n")
        delimiter = lines[0]
        if not delimiter.startswith(b"--"):
            return []
        closing = delimiter + b"--"
        seen: list[str] = []
        in_header_block = False
        for line in lines:
            if line == delimiter:
                in_header_block = True
                continue
            if line == closing:
                in_header_block = False
                continue
            if not in_header_block:
                continue
            if not line:  # blank line: the part's headers end, its content starts
                in_header_block = False
                continue
            if line[: len(_CONTENT_DISPOSITION)].lower() != _CONTENT_DISPOSITION:
                continue
            name = _disposition_name(line)
            if name is None:
                continue
            if len(name) > PART_NAME_LIMIT:
                name = name[:PART_NAME_LIMIT] + NAME_TRUNCATION_MARKER
            if name not in seen:
                seen.append(name)
        return seen


class BodyDiagnosticsMiddleware:
    """ASGI middleware that measures each request body as it streams past.

    Why: See the module docstring — a 422 "Field required" is uninformative
         without knowing whether a body arrived at all. Implemented as raw ASGI
         rather than BaseHTTPMiddleware so the request body keeps streaming
         chunk-by-chunk: a 50 MB RAW upload must never be buffered whole just
         to be counted.
    What: For POST/PUT/PATCH, attaches a RequestBodyStats to the scope and
         wraps `receive` so every `http.request` chunk is tallied. Messages are
         passed through untouched; other methods and non-HTTP scopes bypass the
         wrapper entirely.

         Deliberately NOT recorded: a client disconnect. `http.disconnect` is
         observable here, but a request whose peer vanishes mid-body is aborted
         by the server before validation runs, so it produces no 422 and no
         diagnostic to carry the flag — verified by RST-ing a connection
         mid-upload, which yielded no response and no log line at all. A field
         that is structurally always false is worse than no field: it reads as
         positive evidence the client stayed connected (issue #113).
    Test: tests/test_develop_api.py::TestRequestDiagnostics.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") not in _METHODS_WITH_BODY:
            await self.app(scope, receive, send)
            return

        stats = RequestBodyStats()
        scope[SCOPE_KEY] = stats

        async def counting_receive() -> Message:
            message = await receive()
            if message["type"] == "http.request":
                stats.body_stream_read = True
                body = message.get("body", b"")
                if body:
                    stats.observe(body)
            return message

        await self.app(scope, counting_receive, send)


def describe_request(request: Request) -> dict[str, Any]:
    """Summarise what the server actually received for `request`.

    Why: One place builds the diagnostic so the log line and the HTTP response
         can never drift apart or disagree about what happened.
    What: Returns the request metadata that distinguishes the failure modes of
         issue #113. The `body_*` and `form_part_names*` entries are None when
         BodyDiagnosticsMiddleware did not run for this request (a non-body
         method, or an app built without it). `form_part_names_truncated` says
         whether the body outran the SNIFF_LIMIT window, so a short part list
         under a large body is never misread as a complete one.
    Test: tests/test_develop_api.py::TestRequestDiagnostics.
    """
    headers = request.headers
    stats = request.scope.get(SCOPE_KEY)
    return {
        "method": request.method,
        "path": request.url.path,
        "content_type": headers.get("content-type"),
        "content_length": headers.get("content-length"),
        "transfer_encoding": headers.get("transfer-encoding"),
        "user_agent": headers.get("user-agent"),
        "body_bytes_received": stats.bytes_received if stats is not None else None,
        "body_stream_read": stats.body_stream_read if stats is not None else None,
        "form_part_names": stats.part_names() if stats is not None else None,
        "form_part_names_truncated": stats.sniff_truncated() if stats is not None else None,
    }


class EmptyMultipartBodyError(HTTPException):
    """A multipart request that declared a zero-length body.

    Why: Such a request is malformed by definition — the smallest legal
         multipart body is still its own closing boundary delimiter, so a
         declared length of exactly zero cannot contain the parts the route
         requires and never could have. Letting it fall through to form parsing
         produced a 422 blaming a MISSING `spec` FIELD, which named the client's
         form-building as the fault when the real fault was that no body was
         transmitted at all (issue #113). Answering it up front is the only way
         the error can be accurate.
    What: An HTTPException(400) subclass and nothing more. It exists purely so
         create_app can route it to empty_body_error_handler, which attaches the
         same `request_diagnostic` the 422 handler does — a plain
         HTTPException(400) would be answered by FastAPI's generic handler and
         lose the forensics this module exists to preserve.
    Test: tests/test_develop_api.py::TestRequestDiagnostics::
         test_empty_multipart_body_is_rejected_as_a_bad_request.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=400, detail=detail)


async def empty_body_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """400 handler that reports an empty body AND why we can tell it was empty.

    Why: The whole value of the #113 diagnostic is that it travels in the
         response body, because the Improve page prints `await resp.text()`
         verbatim into its error banner — the artefact a user actually
         screenshots. A 400 that dropped the diagnostic would trade one
         un-diagnosable failure for another; the declared content-length,
         content-type and user-agent are exactly the fields that identified the
         client-side mechanism the first time.
    What: Emits `{"detail": <str>, "request_diagnostic": {...}}` with status 400
         and logs the same at warning level, mirroring
         validation_error_handler's shape so a caller parses both the same way.
         `body_stream_read` is False here by construction: the request is
         refused before anything reads the body, which is the point.
    Test: tests/test_develop_api.py::TestRequestDiagnostics::
         test_empty_multipart_body_is_rejected_as_a_bad_request.
    """
    assert isinstance(exc, EmptyMultipartBodyError)  # noqa: S101 - registered for this type only
    diagnostic = describe_request(request)
    logger.warning(
        "Empty multipart body on %s %s - request_diagnostic=%r",
        request.method,
        request.url.path,
        diagnostic,
    )
    return JSONResponse(
        status_code=400,
        content={"detail": exc.detail, "request_diagnostic": diagnostic},
    )


def _has_missing_body_field(errors: list[Any]) -> bool:
    """True when any validation error is a required BODY field that never arrived."""
    for err in errors:
        if not isinstance(err, dict) or err.get("type") != "missing":
            continue
        loc: list[Any] = list(err.get("loc") or [])
        if loc and loc[0] == "body":
            return True
    return False


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """422 handler that explains WHY a required body field was missing.

    Why: FastAPI's default handler reports only that a field is absent, which
         is the exact ambiguity that left issue #113 unreproducible. Enriching
         the response (not just a server log) matters because the Improve page
         surfaces `await resp.text()` verbatim in its error banner — the fact
         the user screenshots — so the diagnostic travels with the bug report
         even when nobody had devtools open.
    What: Emits FastAPI's `{"detail": [...]}` payload unchanged, so every
         existing client and test keeps working. When (and only when) a
         required BODY field is missing, it also logs a warning and adds a
         `request_diagnostic` object from describe_request(). Non-body
         validation errors (bad query/path params) are passed through
         untouched to keep normal 422s terse.
    Test: tests/test_develop_api.py::TestRequestDiagnostics.
    """
    assert isinstance(exc, RequestValidationError)  # noqa: S101 - registered for this type only
    errors = jsonable_encoder(exc.errors())
    content: dict[str, Any] = {"detail": errors}

    if _has_missing_body_field(errors):
        diagnostic = describe_request(request)
        content["request_diagnostic"] = diagnostic
        logger.warning(
            "Required body field missing on %s %s - request_diagnostic=%r errors=%r",
            request.method,
            request.url.path,
            diagnostic,
            errors,
        )

    return JSONResponse(status_code=422, content=content)
