"""Router-composition tests for the split create_app().

Why: create_app() was refactored from a ~1150-line god-function into a slim
     composition root that include_router()s per-domain APIRouters
     (xgen.api.routers.*). This is a BEHAVIOR-PRESERVING split, so the effective
     route table — every (path, methods, name) — must remain byte-identical to
     the pre-split inline routes, and the shared DI seams (get_job_manager,
     get_settings_store, get_warm_manager, get_config) plus app.state wiring must
     stay intact.
What: Enumerates the app's effective routes (flattening the included routers,
     since FastAPI represents include_router() as a nested route object) and
     asserts the full (path, methods, name) SET equals the expected snapshot.
     Also asserts app.state exposes config/manager/settings_store/warm_manager
     and that the compatibility re-exports still resolve from xgen.api.app.
Test: This module is self-contained and OFFLINE (no model weights, no network).
"""

from __future__ import annotations

from starlette.routing import BaseRoute

from xgen.api import create_app

#: The complete, order-independent effective route table (path, methods, name)
#: that create_app() must expose — identical to pre-refactor main. Sorted for
#: readability only.
_EXPECTED_ROUTES: set[tuple[str, tuple[str, ...], str]] = {
    ("/v1/develop", ("POST",), "post_develop"),
    ("/v1/generate", ("POST",), "post_generate"),
    ("/v1/health", ("GET",), "get_health"),
    ("/v1/infographic", ("POST",), "post_infographic"),
    ("/v1/jobs/{job_id}", ("GET",), "get_job_status"),
    ("/v1/jobs/{job_id}/result", ("GET",), "get_job_result"),
    ("/v1/models", ("GET",), "list_models"),
    ("/v1/models/evict", ("POST",), "post_models_evict"),
    ("/v1/models/warm", ("POST",), "post_models_warm"),
    ("/v1/output/status", ("GET",), "get_output_status"),
    ("/v1/settings", ("GET",), "get_settings"),
    ("/v1/settings", ("PUT",), "put_settings"),
    ("/v1/style/apply", ("POST",), "post_style_apply"),
    ("/v1/style/templates", ("GET",), "get_style_templates"),
    ("/v1/style/templates", ("POST",), "create_style_template"),
    ("/v1/style/templates/{name}", ("DELETE",), "delete_style_template_route"),
    ("/v1/style/templates/{name}", ("GET",), "get_style_template"),
    ("/v1/style/templates/{name}", ("PUT",), "update_style_template"),
    ("/v1/style/templates/{name}/thumbnail", ("GET",), "get_style_template_thumbnail"),
    ("/v1/vault/lock", ("POST",), "post_vault_lock"),
    ("/v1/vault/unlock", ("POST",), "post_vault_unlock"),
    ("/v1/video/extend", ("POST",), "post_video_extend"),
    ("/v1/video/generate", ("POST",), "post_cloud_video"),
    ("/v1/video/models", ("GET",), "list_video_models"),
    # Not a handler: the /v1 namespace seal (see create_app). It claims every
    # /v1 path for every method so an unmatched request is diagnosed here
    # instead of falling through to the Lightbox Mount("/") as a bare 404.
    # Registered LAST, so it never outranks any route above — the ordering
    # this snapshot cannot express is asserted in
    # tests/test_api_v1_namespace_seal.py.
    (
        "/v1/{unmatched_path:path}",
        ("DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"),
        "_unmatched_v1_route",
    ),
}


def _flatten_api_routes(routes: list[BaseRoute]) -> set[tuple[str, tuple[str, ...], str]]:
    """Collect (path, methods, name) for every APIRoute, descending into included routers.

    Why: FastAPI 0.138 represents include_router() as a nested route object
         (carrying `original_router`) rather than copying each sub-route onto the
         parent's `routes` list, so the /v1 APIRoutes are one level down.
    What: Recurses through any route exposing `original_router.routes` and records
         each leaf APIRoute (identified by a non-None `.path` and a `.methods`
         set). Docs/openapi/mount routes (no methods, or the Lightbox Mount) are
         skipped.
    """
    collected: set[tuple[str, tuple[str, ...], str]] = set()
    for route in routes:
        nested = getattr(route, "original_router", None)
        if nested is not None:
            collected |= _flatten_api_routes(list(nested.routes))
            continue
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path is not None and methods:
            collected.add((path, tuple(sorted(methods)), route.name))
    return collected


def test_effective_route_table_matches_snapshot() -> None:
    """Why: Guards against any route silently changing path/method/name during the
         router split — the whole point of a behavior-preserving refactor.
    What: The flattened effective route SET equals _EXPECTED_ROUTES exactly.
    Test: No missing and no extra /v1 routes.
    """
    app = create_app()
    effective = {r for r in _flatten_api_routes(list(app.routes)) if r[0].startswith("/v1")}
    assert effective == _EXPECTED_ROUTES


def test_app_state_wiring_preserved() -> None:
    """Why: Tests and routers read app.state.{config,manager,settings_store,
         warm_manager} directly — the composition root must still set all four.
    What: Each attribute is present and non-None on a freshly built app.
    Test: attribute access does not raise and returns a real object.
    """
    app = create_app()
    assert app.state.config is not None
    assert app.state.manager is not None
    assert app.state.settings_store is not None
    assert app.state.warm_manager is not None


def test_compat_reexports_resolve_from_app_module() -> None:
    """Why: Existing tests import get_job_manager and _read_upload_bounded from
         xgen.api.app — those names must stay importable there after the split.
    What: The re-exports resolve and are the same objects as in xgen.api.deps.
    Test: identity check against the canonical deps module.
    """
    from xgen.api import app as app_mod
    from xgen.api import deps as deps_mod

    assert app_mod.get_job_manager is deps_mod.get_job_manager
    assert app_mod._read_upload_bounded is deps_mod._read_upload_bounded
