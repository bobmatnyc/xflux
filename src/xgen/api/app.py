"""FastAPI application factory for the xgen REST API.

Why: A factory function (create_app) rather than a module-level app instance
     lets tests pass a custom AppConfig (e.g. with tmp output dirs) and
     prevents module-level side effects at import time.
What: create_app() is a slim composition root: it builds the AppConfig,
     SettingsStore, JobManager and WarmModelManager, attaches them (plus the
     config itself) to app.state, registers the XgenError/InvalidRequestError
     exception handlers, includes every per-domain APIRouter (see
     xgen.api.routers), registers the atexit vault-detach, and mounts the
     Lightbox SPA at "/". The route handlers themselves live in
     xgen.api.routers.* and the shared dependencies in xgen.api.deps — this
     module owns wiring, not request handling.
     Routes: POST /v1/generate, POST /v1/infographic, POST /v1/develop,
     POST /v1/style/apply, POST /v1/video/extend, GET/POST /v1/style/templates,
     GET/PUT/DELETE /v1/style/templates/{name},
     GET /v1/style/templates/{name}/thumbnail, GET /v1/jobs/{id},
     GET /v1/jobs/{id}/result, GET /v1/models, GET /v1/health,
     GET/PUT /v1/settings, POST /v1/vault/unlock, POST /v1/vault/lock,
     POST /v1/models/warm, POST /v1/models/evict. When cfg.api_serve_lightbox
     is True (the default), the Lightbox SPA is mounted at "/" after all /v1
     routes so the same uvicorn process serves both the REST API and the
     image-review UI.
Test: TestClient(create_app()) is used in all API tests. The FastAPI import
     at module top-level means this file requires fastapi; it is only imported
     when someone calls create_app() or imports xgen.api.
"""

from __future__ import annotations

import atexit
import contextlib
import warnings
from collections.abc import Iterable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.routing import BaseRoute

import xgen
from xgen import vault
from xgen._api import InvalidRequestError, XgenError

# Re-exported for backwards compatibility: existing tests import
# get_job_manager and _read_upload_bounded from xgen.api.app (their canonical
# home is now xgen.api.deps). Keeping these names importable here preserves the
# public import paths untouched by the router split.
from xgen.api.deps import (  # noqa: F401
    _read_upload_bounded,
    get_config,
    get_job_manager,
    get_settings_store,
    get_warm_manager,
)
from xgen.api.diagnostics import (
    BodyDiagnosticsMiddleware,
    EmptyMultipartBodyError,
    empty_body_error_handler,
    validation_error_handler,
)
from xgen.api.jobs import JobManager
from xgen.api.routers import ALL_ROUTERS
from xgen.api.schemas import ErrorResponse
from xgen.config import AppConfig
from xgen.settings_store import SettingsStore
from xgen.warm_manager import WarmModelManager

#: Methods the /v1 namespace seal claims. Every method any real /v1 route uses
#: must appear here, plus the ones a client can plausibly send by mistake —
#: a method missing from this set falls through to the Lightbox mount and is
#: answered with the bare 404 the seal exists to eliminate.
_SEALED_METHODS: frozenset[str] = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
)


def _methods_registered_for_path(routes: Iterable[BaseRoute], path: str) -> set[str]:
    """Return the HTTP methods real /v1 routes accept for `path` (empty if none).

    Why: The namespace seal must tell "you used the wrong method" (405, which
         needs an accurate Allow header) apart from "this path does not exist"
         (404). Only the live route table can answer that, and it is the same
         table the request just failed to match — so the answer stays correct
         when routes are added or removed.
    What: Scans APIRoutes, descending into included routers (FastAPI represents
         include_router() as a nested route carrying `original_router`, so the
         /v1 routes sit one level down — see tests/test_api_routers.py). Matches
         on each route's compiled path_regex, so parameterised paths such as
         /v1/jobs/{job_id} resolve correctly. The seal itself is skipped: it
         matches every /v1 path and would otherwise report itself as allowed.
    Test: `test_wrong_method_on_a_v1_route_returns_405_with_an_allow_header`,
         `test_allow_header_lists_every_method_a_path_accepts`,
         `test_unregistered_v1_path_is_not_reported_as_a_method_error`.
    """
    allowed: set[str] = set()
    for route in routes:
        original_router = getattr(route, "original_router", None)
        if original_router is not None:
            allowed |= _methods_registered_for_path(original_router.routes, path)
            continue
        methods = getattr(route, "methods", None)
        path_regex = getattr(route, "path_regex", None)
        if methods is None or path_regex is None:
            continue
        # The seal matches every /v1 path; counting it would make every
        # unregistered path look like a method error.
        if getattr(route, "name", None) == "_unmatched_v1_route":
            continue
        if path_regex.fullmatch(path):
            allowed |= {m for m in methods if m != "HEAD"} or set(methods)
    return allowed


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Build and return the xgen REST API FastAPI application.

    Why: Factory pattern allows tests to inject a custom AppConfig (e.g.
         with XGEN_OUTPUT_DIR pointing to a temp directory) without touching
         environment variables or module-level state.
    What: Creates a FastAPI instance; builds the SettingsStore/WarmModelManager/
         JobManager and attaches them (plus the config) to app.state; registers
         XgenError/InvalidRequestError exception handlers; include_router()s
         every per-domain router (xgen.api.routers.ALL_ROUTERS); registers the
         atexit vault-detach; and mounts the Lightbox SPA last.
    Test: create_app() returns a FastAPI instance. TestClient(create_app())
         can call all routes without real model weights.
    """
    cfg = config or AppConfig()
    fast_app = FastAPI(
        title="xgen REST API",
        description="Local image generation REST API backed by MFLUX/MLX on Apple Silicon.",
        version=xgen.__version__,
    )

    settings_store = SettingsStore(path=cfg.get_settings_path())
    warm_manager = WarmModelManager(cfg, settings_store)
    manager = JobManager(
        config=cfg,
        max_history=cfg.api_job_history,
        warm_manager=warm_manager,
        settings_store=settings_store,
    )
    # app.state is the shared read location for every router's DI seams (see
    # xgen.api.deps). config is added here so the upload-size guards,
    # _serve_output_file (JPEG quality) and _settings_response (output-root
    # resolution) can resolve cfg per request instead of capturing it in a
    # factory closure — exactly the byte-for-byte value they read before.
    fast_app.state.config = cfg
    fast_app.state.manager = manager
    fast_app.state.settings_store = settings_store
    fast_app.state.warm_manager = warm_manager

    # Best-effort vault detach on process exit. atexit is the reliable hook for
    # BOTH `xflux serve` (Ctrl-C/SIGTERM) and the desktop .app: the desktop
    # server runs on a daemon thread, so ASGI shutdown events do NOT fire on
    # window-close -> process exit — atexit does (mirrors launcher.py's
    # atexit.register(_remove_app_info_file)). vault.lock() already suppresses
    # its own errors; the outer suppress guards against teardown-time surprises.
    def _vault_lock_on_exit() -> None:
        with contextlib.suppress(Exception):
            vault.lock()

    atexit.register(_vault_lock_on_exit)

    # --- Request-body diagnostics (issue #113) ------------------------------ #
    # Measures each request body as it streams past so an unexplained
    # "Field required" 422 can say whether a body arrived at all, which form
    # parts it carried, and under what content-type. Raw ASGI, so a
    # multi-megabyte RAW upload is still streamed, never buffered.
    fast_app.add_middleware(BodyDiagnosticsMiddleware)

    # --- Exception handlers ------------------------------------------------- #

    # Overrides FastAPI's default RequestValidationError handler. The `detail`
    # payload stays byte-identical; a `request_diagnostic` object is added only
    # when a required BODY field is missing (see xgen.api.diagnostics).
    fast_app.add_exception_handler(RequestValidationError, validation_error_handler)

    # A multipart request that declared Content-Length: 0 is malformed by
    # definition and is refused by the upload guard before form parsing (see
    # xgen.api.deps._reject_empty_multipart_body). Registering the subclass here
    # is what keeps the request_diagnostic attached to that 400 — FastAPI's
    # generic HTTPException handler would emit `detail` alone.
    fast_app.add_exception_handler(EmptyMultipartBodyError, empty_body_error_handler)

    @fast_app.exception_handler(InvalidRequestError)  # type: ignore[misc, unused-ignore]
    async def _invalid_request_handler(request: Request, exc: InvalidRequestError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(error="invalid_request", detail=str(exc)).model_dump(),
        )

    @fast_app.exception_handler(XgenError)  # type: ignore[misc, unused-ignore]
    async def _xgen_error_handler(request: Request, exc: XgenError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(error="xgen_error", detail=str(exc)).model_dump(),
        )

    # --- Routes ------------------------------------------------------------- #
    # Each per-domain router is included in the same order its routes were
    # originally defined inline, so /v1/* is fully registered before the
    # Lightbox mount below (Starlette matches routes in registration order).
    for router in ALL_ROUTERS:
        fast_app.include_router(router)

    # --- /v1 namespace seal (MUST follow the routers, precede the mount) ---- #
    # Without this, the Mount("/") below is the LAST resort for every request,
    # including /v1/*: Starlette scans routes in order and a Mount("/") always
    # reports a FULL match, so it outranks the PARTIAL match a real /v1 route
    # reports when only its METHOD disagrees. The 405 Starlette would otherwise
    # synthesise never happens; the request lands in the Lightbox SPA instead
    # and comes back as a bare 404 {"detail":"Not Found"}. That single response
    # is emitted for three unrelated causes -- a wrong method, a stray trailing
    # slash, and a route that is genuinely absent from the running process --
    # which makes a vanished route indistinguishable from a client typo and
    # costs an investigation every time (see tests/test_api_v1_namespace_seal.py
    # for the reproduction). The seal claims the whole namespace so /v1 answers
    # for itself: 405 + Allow when the path exists under other methods, and an
    # explicit "no route registered" 404 naming the method and path otherwise.
    @fast_app.api_route(  # type: ignore[misc, unused-ignore]
        "/v1/{unmatched_path:path}", methods=sorted(_SEALED_METHODS), include_in_schema=False
    )
    async def _unmatched_v1_route(request: Request, unmatched_path: str) -> JSONResponse:
        allowed = _methods_registered_for_path(fast_app.routes, request.url.path)
        if allowed:
            allow = ", ".join(sorted(allowed))
            return JSONResponse(
                status_code=405,
                headers={"Allow": allow},
                content={
                    "detail": (
                        f"Method {request.method} is not allowed for {request.url.path}. "
                        f"Allowed: {allow}."
                    )
                },
            )
        return JSONResponse(
            status_code=404,
            content={
                "detail": (
                    f"No API route is registered for {request.method} {request.url.path}. "
                    "The path is not part of this server's /v1 API — check "
                    "GET /openapi.json for the routes this process actually serves "
                    "(a long-running server keeps the route table it booted with, "
                    "even though it serves HTML/JS fresh from disk)."
                )
            },
        )

    # --- Lightbox mount (MUST be last) ------------------------------------- #
    # Starlette routes are matched in registration order. The /v1/* APIRoutes
    # above are registered first, so they always win. Mount("/") captures every
    # path that doesn't start with /v1, including /, /app.js, /style.css, and
    # /api/*. Adding any route after this mount would be unreachable.
    #
    # WARNING: do NOT add any routes after this block. They will never be reached.
    if cfg.api_serve_lightbox:
        # Fallback browse root passed to the mount. The Lightbox resolves the
        # root fresh per request from `config` (see
        # xgen.lightbox.app._current_resolved_root), so this value is only the
        # config=None safety net; it honours the persisted output_root override
        # (_resolve_output_base) rather than the raw output_dir so the two paths
        # agree.
        lightbox_root = cfg.api_lightbox_root or cfg._resolve_output_base()
        # Lazy import keeps the module light when fastapi is absent.
        from xgen.lightbox import create_lightbox_app  # noqa: PLC0415

        # The Lightbox app handles a nonexistent root gracefully — root.resolve()
        # works on any path and /api/list returns 404 until images appear.  We do
        # NOT call mkdir here: output_dir (XGEN_OUTPUT_DIR) may
        # live on an external volume whose parent (/Volumes) is root-owned 0755,
        # so an unconditional mkdir would raise PermissionError when the volume is
        # not mounted.  Instead, skip the mount with a warning on any OSError so
        # the REST API continues to serve normally.
        try:
            fast_app.mount("/", create_lightbox_app(root=lightbox_root, config=cfg))
        except OSError as exc:
            warnings.warn(
                f"Lightbox UI not mounted: could not initialise browse root "
                f"{lightbox_root!r}: {exc}. "
                "REST API (/v1/*) is unaffected. "
                "Set XGEN_API_SERVE_LIGHTBOX=0 to suppress this warning.",
                stacklevel=2,
            )

    return fast_app
