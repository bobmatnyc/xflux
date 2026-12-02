"""Reachability tests for the /v1 API namespace with the Lightbox mounted.

Why: A route can be registered and still be unreachable, and until now nothing
     tested the difference. tests/test_api_routers.py snapshots the route TABLE;
     every other API test builds its client with api_serve_lightbox=False. But
     the desktop app and `xflux serve` both run with the Lightbox MOUNTED, and
     a Mount("/") reports a FULL match for every path — outranking the PARTIAL
     match a real /v1 route reports when only its method disagrees. So in the
     one configuration users actually run, a wrong method, a stray trailing
     slash, and a route genuinely missing from the process all collapsed into
     the same bare 404 {"detail":"Not Found"} emitted by the SPA. That
     ambiguity is what makes a vanished route cost an investigation: the
     response says nothing about which of the three happened. These tests pin
     the seal that keeps /v1 answering for itself, and — the part the table
     snapshot cannot do — assert every /v1 route is still REACHABLE past the
     mount, so a future route_class, ordering, or mount change cannot silently
     swallow the API.
What: Builds create_app() in the PRODUCTION shape (api_serve_lightbox=True) and
     drives it through TestClient: every expected path reaches its handler, a
     wrong method yields 405 + an accurate Allow, an absent path yields a 404
     that names the method and path, and the Lightbox itself still serves.
Test: pytest tests/test_api_v1_namespace_seal.py -- fully offline: every
     assertion reads routing outcomes only (no model weights, no network, no
     request bodies that would start a job).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.api import create_app
from xgen.api.app import _methods_registered_for_path
from xgen.config import AppConfig

#: Every path the /v1 API must expose, with the methods it must accept. Kept in
#: this module deliberately rather than derived from the app: a test that asks
#: the app what it serves cannot notice the app serving less than it should.
#: Mirrors _EXPECTED_ROUTES in tests/test_api_routers.py; that one guards the
#: route table, this one guards reachability past the Lightbox mount.
_EXPECTED_V1: dict[str, set[str]] = {
    "/v1/develop": {"POST"},
    "/v1/generate": {"POST"},
    "/v1/health": {"GET"},
    "/v1/infographic": {"POST"},
    "/v1/jobs/{job_id}": {"GET"},
    "/v1/jobs/{job_id}/result": {"GET"},
    "/v1/models": {"GET"},
    "/v1/models/evict": {"POST"},
    "/v1/models/warm": {"POST"},
    "/v1/settings": {"GET", "PUT"},
    "/v1/style/apply": {"POST"},
    "/v1/style/templates": {"GET", "POST"},
    "/v1/style/templates/{name}": {"DELETE", "GET", "PUT"},
    "/v1/style/templates/{name}/thumbnail": {"GET"},
    "/v1/vault/lock": {"POST"},
    "/v1/vault/unlock": {"POST"},
    "/v1/video/extend": {"POST"},
    "/v1/video/generate": {"POST"},
    "/v1/video/models": {"GET"},
}

#: Concrete values substituted for path parameters when a template path is
#: requested. The values need not exist — reachability is proven by the handler
#: answering at all (404-for-this-job-id is a handler answer; the seal's 404 is
#: not), so nothing here creates jobs or templates.
_PATH_PARAMS = {"job_id": "00000000-0000-0000-0000-000000000000", "name": "no-such-template"}

#: The seal's 404 always names the method and path it refused; the SPA's bare
#: mount-fallthrough 404 never does. This substring is what tells them apart.
_SEAL_404_MARKER = "No API route is registered for"


#: The probe method. No real /v1 route uses PATCH, and the seal claims it — so
#: a PATCH is guaranteed to reach the seal, which answers from the live route
#: table without any handler running. That matters: several /v1 routes take no
#: body at all (POST /v1/models/warm enqueues a ~30 GB model load and takes the
#: cross-process render lock; the vault routes change process state), so a probe
#: that actually invoked them would be both slow and destructive to the rest of
#: the session. Asking the seal instead reads the same table the request would
#: have matched against, which is exactly the fact under test.
_PROBE_METHOD = "PATCH"


def _concrete(path: str) -> str:
    """Substitute _PATH_PARAMS into a route template so it can be requested."""
    for key, value in _PATH_PARAMS.items():
        path = path.replace("{" + key + "}", value)
    return path


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    """A TestClient over create_app() in its PRODUCTION shape: Lightbox mounted.

    Why: api_serve_lightbox=True is the whole point — every other API test
         suite disables it, which is precisely how the mount-swallowing went
         unnoticed. The Lightbox root is an empty tmp_path so the mount is real
         but serves no images. settings_path is redirected into tmp_path too:
         the developer's real settings.json may carry keep_warm=true, which
         would make this app hold the cross-process render lock and fail
         tests/test_render_lock.py later in the same session.
    """
    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "output",
        develop_scratch_dir=tmp_path / "scratch",
        organize_by_date=False,
        api_serve_lightbox=True,
        api_lightbox_root=tmp_path / "browse",
        settings_path=tmp_path / "settings.json",
    )
    (tmp_path / "browse").mkdir()
    with TestClient(create_app(cfg)) as test_client:
        yield test_client


@pytest.mark.parametrize("path", sorted(_EXPECTED_V1))
def test_every_expected_v1_path_is_reachable_past_the_lightbox_mount(
    client: TestClient, path: str
) -> None:
    """The path is served, by exactly the methods it is supposed to serve.

    Why: This is the assertion a vanished route fails. Drop a router from
         ALL_ROUTERS, give it a route_class that mis-registers, or move the
         Lightbox mount ahead of the routers, and the path stops being claimed:
         the probe comes back as the seal's 404 naming the path, instead of a
         405 listing its methods. Before the seal existed this same breakage
         produced a bare {"detail":"Not Found"} from the SPA — indistinguishable
         from a client typo, which is what made the original report so
         expensive to chase.
    """
    response = client.request(_PROBE_METHOD, _concrete(path))

    assert response.status_code == 405, (
        f"{path} is NOT reachable in the running app — expected a 405 naming its "
        f"methods, got {response.status_code}: {response.text}"
    )
    allowed = {m.strip() for m in response.headers["Allow"].split(",")}
    assert allowed == _EXPECTED_V1[path], f"{path} serves {allowed}, expected {_EXPECTED_V1[path]}"


@pytest.mark.parametrize("path", ["/v1/health", "/v1/models", "/v1/settings"])
def test_read_only_routes_run_their_handlers_past_the_mount(client: TestClient, path: str) -> None:
    """Routing is not just claimed — the handler actually answers.

    Why: The Allow-based probe above proves the route table is intact, but it
         is answered by the seal. These three routes are free of side effects
         (no model load, no job, no state change), so they can be invoked for
         real to prove the request reaches a handler rather than the SPA mount.
    """
    response = client.get(path)

    assert response.status_code == 200, response.text
    assert _SEAL_404_MARKER not in response.text


def test_wrong_method_on_a_v1_route_returns_405_with_an_allow_header(
    client: TestClient,
) -> None:
    """GET /v1/develop is a method error, not a missing path.

    Why: This is the exact response the Lightbox mount used to swallow. Before
         the seal it was a bare 404 {"detail":"Not Found"} — identical to the
         response for a route that does not exist at all.
    """
    response = client.get("/v1/develop")

    assert response.status_code == 405, response.text
    assert response.headers["Allow"] == "POST"
    assert "/v1/develop" in response.json()["detail"]


def test_allow_header_lists_every_method_a_path_accepts(client: TestClient) -> None:
    """A path served by several routes reports all of them, not just the first."""
    response = client.delete("/v1/settings")

    assert response.status_code == 405, response.text
    assert response.headers["Allow"] == "GET, PUT"


def test_unregistered_v1_path_is_not_reported_as_a_method_error(
    client: TestClient,
) -> None:
    """An absent path yields the seal's 404 naming the method and path.

    Why: 404-vs-405 is the distinction the whole seal exists to make. A path
         that no route claims must never borrow another route's Allow list.
    """
    response = client.post("/v1/definitely-not-a-route")

    assert response.status_code == 404, response.text
    assert "Allow" not in response.headers
    detail = response.json()["detail"]
    assert _SEAL_404_MARKER in detail
    assert "POST /v1/definitely-not-a-route" in detail


def test_trailing_slash_on_a_real_route_is_diagnosed_rather_than_swallowed(
    client: TestClient,
) -> None:
    """POST /v1/develop/ names itself instead of returning the SPA's bare 404."""
    response = client.post("/v1/develop/")

    assert response.status_code == 404, response.text
    assert _SEAL_404_MARKER in response.json()["detail"]
    assert response.json()["detail"] != "Not Found"


def test_the_seal_never_shadows_a_real_route(client: TestClient) -> None:
    """A correct request still reaches its handler, seal or no seal.

    Why: The seal claims /v1/{path:path} for seven methods. Registered after
         the routers it must lose to all of them; registered before, it would
         swallow the entire API — the opposite, worse failure.
    """
    response = client.get("/v1/health")

    assert response.status_code == 200, response.text
    assert _SEAL_404_MARKER not in response.text


def test_lightbox_still_serves_its_own_paths(client: TestClient) -> None:
    """The seal is scoped to /v1 — the SPA mount keeps everything else."""
    for path in ("/", "/improve", "/improve.js"):
        response = client.get(path)
        assert response.status_code == 200, f"{path}: {response.status_code}"


def test_methods_registered_for_path_ignores_the_seal_itself(client: TestClient) -> None:
    """The helper must not count the catch-all as a route that serves a path.

    Why: The seal matches every /v1 path by construction. Counting it would
         make every unregistered path report 405 with a seven-method Allow —
         turning "this route is gone" back into a misleading answer.
         Reads the fixture's app rather than building a second one: an app
         created outside the fixture's `with` block is never shut down, and its
         WarmModelManager can keep the cross-process render lock for the rest
         of the session.
    """
    routes = client.app.routes  # type: ignore[attr-defined]

    assert _methods_registered_for_path(routes, "/v1/develop") == {"POST"}
    assert _methods_registered_for_path(routes, "/v1/definitely-not-a-route") == set()
