"""Shared FastAPI dependencies and upload helpers for the xgen REST routers.

Why: The per-domain routers (xgen.api.routers.*) all need the SAME handful of
     request-scoped seams — the JobManager, SettingsStore, WarmModelManager, and
     AppConfig that create_app() builds once and attaches to app.state — plus the
     body-size cap and bounded-read hardening shared by every body-accepting
     route. Housing them here (rather than in create_app's closure) is what lets
     the routers be defined at import time without reaching into the factory.
What: Provides get_config/get_job_manager/get_settings_store/get_warm_manager
     (typed app.state accessors, overridable via app.dependency_overrides), the
     _read_upload_bounded bounded streaming read, the two composable body guards
     (body_size_guard — the size cap alone, usable on any route;
     multipart_upload_guard — the cap PLUS the multipart-only 415/400
     rejections), the BoundedBodyRoute route class that applies the same cap to
     routes whose body FastAPI buffers before dependencies run, and the
     client-filename suffix sanitisers.
Test: Exercised indirectly through every API test (all routes depend on these).
     get_job_manager's override seam is covered by
     TestJobManagerDependencyOverride in tests/test_rest_api.py; _read_upload_bounded
     is called directly in tests/test_develop_api.py.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any

from fastapi import Depends, HTTPException, Request, params
from fastapi.routing import APIRoute
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.responses import Response

from xgen.api.diagnostics import EmptyMultipartBodyError
from xgen.api.jobs import JobManager
from xgen.config import AppConfig
from xgen.develop.raw import RAW_EXTENSIONS
from xgen.media_type import parsed_media_type, raw_media_type
from xgen.settings_store import SettingsStore
from xgen.warm_manager import WarmModelManager

#: Raster extensions accepted alongside RAW_EXTENSIONS for multipart uploads.
_RASTER_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})

#: Video extensions accepted for POST /v1/video/extend multipart uploads.
_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"})

#: Chunk size (bytes) used by _read_upload_bounded's streaming read.
_UPLOAD_READ_CHUNK_SIZE: int = 1024 * 1024  # 1 MiB

#: The one media type Starlette's form parser recognises for file uploads, in the
#: exact lowercase spelling it compares against.
MULTIPART_FORM_DATA: str = "multipart/form-data"

#: Longest client-supplied media type echoed back in the 415 detail. The echo is
#: what makes the error self-diagnosing (the caller sees the casing it sent), but
#: it is client-controlled text, so it is bounded rather than reproduced whole.
_ECHOED_MEDIA_TYPE_LIMIT: int = 64


def get_config(request: Request) -> AppConfig:
    """Return the request's AppConfig (DI seam for cfg-reading routes/guards).

    Why: The routers must resolve the SAME AppConfig create_app() built and
         attached to app.state.config — the upload-size guards, _serve_output_file
         (JPEG quality) and _settings_response (output-root resolution) all read
         it. Exposing it as a typed dependency lets the guards read cfg per
         request (mirroring the original inline reads: a config change takes
         effect on the next request) without capturing it in a factory closure.
    What: Returns request.app.state.config, unchanged.
    Test: Exercised by every route that depends on cfg (upload guards, settings,
         job-result re-encode).
    """
    cfg: AppConfig = request.app.state.config
    return cfg


def get_job_manager(request: Request) -> JobManager:
    """Return the request's JobManager (DI seam for the job-submission/status routes).

    Why: A dozen-plus routes (POST /v1/generate, /v1/develop, /v1/style/apply,
         /v1/video/extend, /v1/infographic, /v1/models/warm, /v1/models/evict,
         /v1/vault/lock, GET /v1/jobs/{id}, GET /v1/jobs/{id}/result,
         GET /v1/health, PUT /v1/settings) all read the SAME JobManager
         instance — the one create_app() builds once and attaches to
         app.state.manager. Wrapping that access as a typed FastAPI
         dependency lets tests substitute a fake via
         app.dependency_overrides[get_job_manager] instead of monkeypatching
         module globals, while the default implementation returns exactly
         the object create_app() constructed — this function changes
         nothing about WHAT is returned, only HOW routes ask for it.
    What: Returns request.app.state.manager, unchanged.
    Test: See TestJobManagerDependencyOverride in tests/test_rest_api.py — a
         fake JobManager installed via app.dependency_overrides is used by a
         route instead of the real one. Every other existing test keeps
         reading app.state.manager directly and keeps passing unchanged.
    """
    manager: JobManager = request.app.state.manager
    return manager


def get_settings_store(request: Request) -> SettingsStore:
    """Return the request's SettingsStore (DI seam for the settings/vault routes).

    Why: Same rationale as get_job_manager — wraps the existing
         app.state.settings_store access (GET/PUT /v1/settings, POST
         /v1/vault/unlock) as a typed dependency so tests can override it
         via app.dependency_overrides without touching module globals.
    What: Returns request.app.state.settings_store, unchanged.
    Test: See get_job_manager's Test note; the same
         app.dependency_overrides mechanism applies to this dependency.
    """
    store: SettingsStore = request.app.state.settings_store
    return store


def get_warm_manager(request: Request) -> WarmModelManager:
    """Return the request's WarmModelManager (DI seam for GET/PUT /v1/settings).

    Why: Same rationale as get_job_manager — wraps the existing
         app.state.warm_manager access as a typed dependency.
    What: Returns request.app.state.warm_manager, unchanged.
    Test: See get_job_manager's Test note.
    """
    warm_manager: WarmModelManager = request.app.state.warm_manager
    return warm_manager


async def _read_upload_bounded(file: StarletteUploadFile, max_bytes: int) -> bytes:
    """Read an UploadFile's body in bounded chunks, rejecting oversized uploads.

    Why: `await file.read()` with no size argument buffers the ENTIRE request
         body before any size check can run — a client that lies about (or
         omits) Content-Length can still force an arbitrarily large read/write.
         Reading in fixed-size chunks and checking the running total after
         each one bounds the worst case to one chunk over the limit,
         independent of whatever the client claimed up front.
    What: Reads up to max_bytes worth of data in _UPLOAD_READ_CHUNK_SIZE
          chunks; raises HTTPException(413) with a clean JSON-serialisable
          detail as soon as the running total exceeds max_bytes. Returns the
          concatenated bytes when the stream ends within budget.
    Test: See tests/test_develop_api.py — TestClient upload chunking makes a
          truly lying Content-Length hard to simulate over HTTP, so this is
          also exercised directly with a fake UploadFile whose declared size
          disagrees with its actual body length.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_READ_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Upload exceeds the maximum allowed size of {max_bytes} "
                    "bytes (configure via XGEN_API_MAX_UPLOAD_MB)."
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_body_bounded(request: Request, max_bytes: int) -> bytes:
    """Read a request's RAW body in bounded chunks, rejecting oversized bodies.

    Why: The Content-Length cap in _enforce_body_size is only as honest as the
         client's declared header — a chunked request (`Transfer-Encoding:
         chunked`) declares no length at all, so the cap has nothing to compare
         and `await request.json()` goes on to buffer the whole body into RSS.
         Verified live: before this helper, a 2 MiB chunked JSON body under a
         1 MiB cap was accepted (200, job queued) purely by omitting one header.
         That is the same defeat-by-one-header shape as the media-type-casing
         bypass, so the JSON path gets the same two-layer treatment the multipart
         path has had: a cheap declared-length pre-check, then an authoritative
         bound during the actual read. This is the body-stream twin of
         _read_upload_bounded (which bounds a parsed multipart part).
    What: Iterates request.stream() and raises HTTPException(413) — the same
          detail wording as _read_upload_bounded — as soon as the running total
          exceeds max_bytes, bounding the worst case to one chunk over the limit.
          Returns the concatenated bytes when the stream ends within budget.
    Test: TestChunkedBodyIsBounded in tests/test_generate_api.py sends a chunked
          (Content-Length-less) oversized body and asserts 413.
    """
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Upload exceeds the maximum allowed size of {max_bytes} "
                    "bytes (configure via XGEN_API_MAX_UPLOAD_MB)."
                ),
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _declared_content_length(request: Request) -> int | None:
    """Return the request's DECLARED body length, or None when it declared none.

    Why: Two separate decisions read this header and must read it identically —
         the size cap (is the declared length over budget?) and the empty-body
         rejection (did the client declare exactly zero?). A malformed value is
         not a length, so it is reported as "not declared" rather than guessed
         at, which keeps a junk header from ever standing in for a real number.
    What: Parses the Content-Length header as an int; returns None when the
         header is absent or unparseable.
    Test: Covered through both callers — the 413 cap (TestUploadSizeCap in
         tests/test_develop_api.py) and the 400 empty-body rejection
         (TestRequestDiagnostics in tests/test_develop_api.py).
    """
    raw = request.headers.get("content-length")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


async def _enforce_body_size(request: Request, cfg: AppConfig) -> int:
    """Enforce AppConfig.api_max_upload_mb via the declared Content-Length header.

    Why: A fast pre-read rejection of oversized bodies using the client-declared
         Content-Length as a cheap first check (the authoritative bound is still
         enforced during the actual read by _read_upload_bounded /
         _read_body_bounded, since a client can lie about or omit this header).
         This is the single source of truth for that check, shared by
         body_size_guard (and through it multipart_upload_guard) and by
         BoundedBodyRoute.

         The cap is content-type BLIND on purpose. It used to be gated on the
         body looking like multipart, which left POST /v1/generate's JSON shape
         (its other body shape on the same route) deliberately unbounded. That
         gate was wrong for this application: `await request.json()` with no
         bound buffers the entire body into RSS, and unified memory is precisely
         the resource MemoryGuard exists to defend (`--max-rss`, the
         os._exit(137) RSS watchdog, `--low-ram` eviction), because MLX already
         peaks at 20-38 GB for the large models. Which SHAPE a body claims to be
         says nothing about how much memory buffering it costs, so the cap asks
         only how big the caller says the body is. Being content-type blind is
         maximally over-inclusive, which subsumes the former PREFIX gate:
         `multipart/form-data-evil` is capped because everything is, not because
         of how its media type is spelled.
    What: Reads cfg.api_max_upload_mb once per call (mirrors a config change
         taking effect on the next request) and, when the declared Content-Length
         header exceeds it, raises HTTPException(413). Returns the computed
         max_upload_bytes so call sites can reuse it for the subsequent bounded
         read.

         This function decides ONLY the size question. The 415 media-type-casing
         rejection and the 400 empty-body rejection used to live here too, which
         made the cap unmountable on a JSON-only route: a route that never
         accepts multipart would have answered an odd-cased multipart body with
         "your media type casing is wrong" — a fresh false diagnosis of exactly
         the #113 kind. They now live in multipart_upload_guard, which only the
         multipart-accepting routes mount.
    Test: See TestUploadSizeCap (test_develop_api.py), TestUploadCap
         (test_video_extend_api.py), TestMediaTypeCasing and
         TestCapGateIsOverInclusive (test_generate_api.py),
         TestJsonRouteBodyCap (test_json_route_body_cap.py).
    """
    max_upload_bytes = cfg.api_max_upload_mb * 1024 * 1024
    declared_length = _declared_content_length(request)
    if declared_length is not None and declared_length > max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Request body ({declared_length} bytes) exceeds the "
                f"maximum allowed upload size of {max_upload_bytes} "
                "bytes (configure via XGEN_API_MAX_UPLOAD_MB)."
            ),
        )
    return max_upload_bytes


def _reject_odd_cased_multipart(content_type: str) -> None:
    """Refuse a multipart request whose media type is not spelled in lowercase.

    Why: Starlette's form parser compares the media type against the literal
         lowercase `multipart/form-data`, and python-multipart's
         parse_options_header normalises the case only when the header carries
         NO parameters — every real multipart body carries `boundary=`, so an
         odd-cased one reaches that comparison unnormalised and loses. The body
         is then never parsed as a form: the request arrives as an empty
         FormData and fails validation complaining that a field the client
         demonstrably SENT is "missing". That 422 names the wrong cause, which
         is precisely the class of unreproducible report issue #113 was about.
         Since no odd-cased multipart request can succeed, refusing it up front
         costs no working client anything and replaces a misleading error with
         an accurate one.
    What: Raises HTTPException(415) whose detail names media-type casing as the
         problem and echoes back (bounded) what the client sent. Called only
         when the media type is EXACTLY multipart/form-data case-insensitively
         (never for a merely prefix-matching type like
         `multipart/form-data-evil`, which is a different media type and would
         be misdiagnosed as a casing problem), and only AFTER the size cap has
         been applied — a non-multipart body on a multipart-only route keeps its
         existing 422, unchanged.
    Test: TestMediaTypeCasing in tests/test_generate_api.py — an odd-cased body
         gets 415 with "case" in the detail on both /v1/generate and /v1/develop;
         an uppercase BOUNDARY on a correctly-cased body still parses (200).
    """
    raw = raw_media_type(content_type)
    if raw == MULTIPART_FORM_DATA:
        return
    echoed = raw[:_ECHOED_MEDIA_TYPE_LIMIT]
    raise HTTPException(
        status_code=415,
        detail=(
            f"Unsupported Content-Type casing: received media type {echoed!r}. "
            f"HTTP media types are case-insensitive (RFC 9110), but this server's "
            f"multipart parser matches the lowercase spelling {MULTIPART_FORM_DATA!r} "
            "only, so an odd-cased multipart body is parsed as no form data at all "
            "and would otherwise fail later with a misleading 'field required' error. "
            f"Resend with the media type lowercased as {MULTIPART_FORM_DATA!r}; "
            "parameters such as boundary are case-sensitive and must NOT be changed."
        ),
    )


def _reject_empty_multipart_body(declared_length: int | None) -> None:
    """Refuse a multipart request that declared a zero-length body.

    Why: `Content-Type: multipart/form-data` with `Content-Length: 0` is
         malformed by definition — the smallest legal multipart body is still
         its own closing boundary delimiter, so zero bytes cannot frame a single
         part. Left alone it reached form parsing, produced an empty FormData,
         and failed with a 422 naming a required field as MISSING, which blamed
         the client's form-building for a body that was never transmitted. That
         is the misdirection issue #113 spent its whole life chasing: the
         captured recurrence showed a correct
         `multipart/form-data; boundary=----WebKitFormBoundary…` header,
         `Content-Length: 0`, and zero bytes on the wire — the client had built
         the form and WebKit sent no body for it. Refusing it here costs no
         working client anything (no such request can ever succeed) and replaces
         a wrong diagnosis with the true one.
    What: Raises EmptyMultipartBodyError (a 400 routed to
         xgen.api.diagnostics.empty_body_error_handler, which attaches the
         request_diagnostic) when and only when the client DECLARED a length of
         exactly zero.

         An ABSENT Content-Length is deliberately NOT treated as empty, even
         though a request with neither Content-Length nor Transfer-Encoding is
         also body-less per RFC 9112 6.3. A body streamed without a declared
         length is legitimate (chunked transfer, and HTTP/2 in general), so
         rejecting on absence would refuse real uploads to protect against a
         shape nothing observed has ever produced. Those keep the existing 422 —
         which now carries the diagnostic that would identify them.
    Test: TestRequestDiagnostics in tests/test_develop_api.py —
         test_empty_multipart_body_is_rejected_as_a_bad_request, plus
         test_odd_cased_empty_multipart_still_gets_its_415 for the ordering.
    """
    if declared_length != 0:
        return
    raise EmptyMultipartBodyError(
        "Empty request body: this request declared "
        f"Content-Type: {MULTIPART_FORM_DATA} but Content-Length: 0, so no form "
        "parts were transmitted. A multipart body must carry at least its "
        "closing boundary delimiter, so this request could not have contained "
        "the fields the route requires — the client serialised the multipart "
        "headers and then sent no body at all. This is NOT a missing field: do "
        "not add or rename form parts. Known cause (issue #113): WebKit / "
        "WKWebView can send a body-less POST for a FormData containing a File "
        "whose bytes it cannot read or whose upload stream it cannot replay. "
        "Read the file's bytes into memory and send those, then retry."
    )


async def body_size_guard(request: Request) -> int:
    """Size-cap dependency, mountable on ANY route whatever body shape it takes.

    Why: The size cap and the multipart-only rejections used to be one guard, so
         mounting "the cap" anywhere also mounted a 415 that blames media-type
         casing. On a route that never accepts multipart that answer is simply
         false, and inventing a wrong diagnosis is the failure mode this codebase
         spent issue #113 eliminating. Splitting them makes the cap composable:
         this dependency answers only "is the declared body too big?".
    What: Resolves cfg via app.state (get_config) and delegates to
         _enforce_body_size. Returns max_upload_bytes for the caller's subsequent
         bounded read.

         NOTE the reach of a dependency: FastAPI reads a route's declared body
         BEFORE it solves that route's dependencies (fastapi.routing's request
         handler awaits request.body()/request.form() first, then calls
         solve_dependencies). So mounting this on a route whose signature
         declares a Pydantic body model would cap the request only AFTER the body
         had already been buffered — which is precisely the memory the cap
         exists to protect. Those routes are capped by BoundedBodyRoute instead;
         this dependency is for routes that read their own body (POST
         /v1/generate) or parse it as a form (the multipart routes, via
         multipart_upload_guard).
    Test: See TestMediaTypeCasing and TestCapGateIsOverInclusive
         (test_generate_api.py), TestUploadSizeCap (test_develop_api.py),
         TestUploadCap (test_video_extend_api.py).
    """
    return await _enforce_body_size(request, get_config(request))


async def multipart_upload_guard(
    request: Request, max_upload_bytes: int = Depends(body_size_guard)
) -> int:
    """Size cap PLUS the two multipart-only rejections (415 casing, 400 empty body).

    Why: Only a route that actually accepts multipart/form-data may answer a
         request by talking about multipart. The four such routes (generate,
         develop, style/apply, video/extend) mount this; the JSON-only routes
         mount nothing of the sort and keep their ordinary wrong-content-type
         422. This is the whole reason the guard was split: the rejections are
         route-shape-specific, the cap is not.
    What: Composes body_size_guard (so the 413 is decided FIRST — an oversized
         odd-cased request is refused for being oversized, exactly as before, and
         the 415 path can never become a way to skip the cap), then, when the
         media type is EXACTLY multipart/form-data case-insensitively, applies
         _reject_odd_cased_multipart (415) and _reject_empty_multipart_body
         (400). Returns max_upload_bytes unchanged.

         The two comparisons deliberately differ and fail in opposite
         directions: the cap is content-type blind (over-inclusive — anything it
         declines to cap is read unbounded), while this gate uses exact EQUALITY
         (under-inclusive — it refuses a request outright, so only a GENUINE
         multipart type may be blamed on its casing). `multipart/form-data-evil`
         is a different media type, not odd-cased multipart, and keeps its
         ordinary 422.
    Test: See TestMediaTypeCasing (test_generate_api.py), TestRequestDiagnostics
         (test_develop_api.py).
    """
    content_type = request.headers.get("content-type", "")
    if parsed_media_type(content_type) == MULTIPART_FORM_DATA:
        _reject_odd_cased_multipart(content_type)
        _reject_empty_multipart_body(_declared_content_length(request))
    return max_upload_bytes


class BoundedBodyRoute(APIRoute):
    """APIRoute that applies the body-size cap to bodies FastAPI buffers whole.

    Why: A `Depends` cannot cap those routes. FastAPI's request handler awaits
         request.body() (or request.form()) BEFORE calling solve_dependencies, so
         on any route whose signature declares a Pydantic body model the entire
         body is already in memory by the time a guard dependency runs — the guard
         would return 413 having already paid the RSS cost the cap exists to
         avoid. Verified directly against the installed FastAPI: a dependency on
         such a route observes `request._body` already cached, while one on a
         route taking a bare Request does not. Since unified memory is the scarce
         resource here (MemoryGuard's os._exit(137) RSS watchdog; MLX peaking at
         20-38 GB), a cap that fires after the buffering is no cap at all.
    What: Wraps the route handler so that, for routes with a NON-form body field,
         the declared-length cap runs and the body is then read through
         _read_body_bounded before FastAPI touches it — the read is bounded even
         with no Content-Length (a chunked body). The bytes are handed to
         Starlette's own body cache, so FastAPI's parsing, validation, error
         shapes and OpenAPI schema are completely unchanged; only the read is
         bounded.

         Routes whose body field is a Form/File field are left alone: Starlette's
         multipart parser spools parts to disk rather than buffering them whole,
         and those routes already carry multipart_upload_guard plus the per-part
         _read_upload_bounded. Reading their body into memory here would undo
         that. Routes with no body field at all (POST /v1/generate, which reads
         its own body; /v1/models/warm; /v1/vault/lock) are also left alone.

         The selection is structural, not a list of paths: "does FastAPI buffer
         this route's body?" is exactly the question the cap cares about, so a
         future JSON route on a router using this class is capped without anyone
         remembering to add it.
    Test: TestJsonRouteBodyCap in tests/test_json_route_body_cap.py — an
         oversized JSON body (declared and chunked) to a JSON-only route is 413,
         a normal one is untouched, and no JSON route ever answers 415.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        """Return the route handler, wrapped with the cap when the body is buffered."""
        original_handler = super().get_route_handler()
        body_field = self.body_field
        if body_field is None or isinstance(body_field.field_info, params.Form):
            return original_handler

        async def bounded_body_handler(request: Request) -> Response:
            max_upload_bytes = await _enforce_body_size(request, get_config(request))
            # Starlette caches the body here and every later read (FastAPI's
            # request.body()/json(), an endpoint's own request.json()) is served
            # from that cache — so this bounded read IS the read.
            request._body = await _read_body_bounded(request, max_upload_bytes)
            return await original_handler(request)

        return bounded_body_handler


# Re-export the guard callables' type for any caller that wants to annotate them.
UploadSizeGuard = Callable[[Request], Awaitable[int]]


def _safe_upload_suffix(filename: str | None) -> str:
    """Return a safe filesystem suffix derived from a client-supplied filename.

    Why: UploadFile.filename is entirely client-controlled and must NEVER be
         used as (or to build) an on-disk path — that is a path-traversal /
         arbitrary-write vector. Only a validated extension is extracted; the
         actual on-disk name is always a fresh UUID (see post_develop).
    What: Returns Path(filename).suffix.lower() when it is a known RAW or
          raster extension; otherwise returns "" (no extension). None/empty
          input returns "".
    Test: "../../etc/passwd.CR2" -> ".cr2"; "photo.PNG" -> ".png";
          "no_extension" -> ""; None -> "".
    """
    if not filename:
        return ""
    suffix = Path(filename).suffix.lower()
    if suffix in RAW_EXTENSIONS or suffix in _RASTER_EXTENSIONS:
        return suffix
    return ""


def _safe_video_suffix(filename: str | None) -> str:
    """Return a safe filesystem suffix derived from a client-supplied video filename.

    Why: Same path-traversal / arbitrary-write concern as _safe_upload_suffix,
         but for POST /v1/video/extend uploads — only a validated VIDEO
         extension is extracted; the on-disk name is always a fresh UUID.
    What: Returns Path(filename).suffix.lower() when it is a known video
          extension; otherwise "" (no extension). None/empty input returns "".
    Test: "../evil.mp4" -> ".mp4"; "clip.MOV" -> ".mov"; "photo.png" -> "";
          None -> "".
    """
    if not filename:
        return ""
    suffix = Path(filename).suffix.lower()
    if suffix in _VIDEO_EXTENSIONS:
        return suffix
    return ""
