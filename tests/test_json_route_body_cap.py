"""The JSON-only routes enforce XGEN_API_MAX_UPLOAD_MB on the bodies they buffer.

Why: 038b185 capped POST /v1/generate's body of any media type because an
     unbounded body read buffers straight into RSS, and unified memory is the
     resource MemoryGuard's os._exit(137) watchdog exists to defend (MLX peaks at
     20-38 GB). Six routes that read a JSON body were left uncapped by that
     commit — POST /v1/infographic, POST /v1/video/generate, PUT /v1/settings,
     POST /v1/vault/unlock, POST /v1/style/templates and
     PUT /v1/style/templates/{name} — for a specific reason: the guard coupled
     the cap to a 415 that blames media-type CASING, and mounting it on a route
     that never accepts multipart would have invented exactly the kind of false
     diagnosis issue #113 was about. Splitting the guard removes that objection.
What: Exercises the cap on the JSON routes (declared-length and chunked), the
     ordinary requests that must stay untouched, and the fact that no JSON route
     ever answers 415.
Test: See individual test docstrings. All OFFLINE — no job runs to completion
     here, only submission/rejection is asserted.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.config import AppConfig

#: A body comfortably over the 1 MiB cap the fixture configures.
_OVERSIZED_PADDING = "A" * (2 * 1024 * 1024)

#: Boundary used for the raw odd-cased multipart bodies below.
_BOUNDARY = "TestBoundary123"


@pytest.fixture
def capped_client(tmp_path: Path) -> Iterator[TestClient]:
    """A create_app() client with a 1 MiB upload cap and an isolated output dir."""
    from xgen.api import create_app

    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path,
        organize_by_date=False,
        api_serve_lightbox=False,
        api_max_upload_mb=1,
    )
    with TestClient(create_app(cfg)) as client:
        yield client


def _raw_multipart(fields: dict[str, str]) -> bytes:
    """Build a minimal multipart/form-data body (used with a deliberately odd-cased header)."""
    lines: list[bytes] = []
    for name, value in fields.items():
        lines += [
            f"--{_BOUNDARY}".encode(),
            f'Content-Disposition: form-data; name="{name}"'.encode(),
            b"",
            value.encode(),
        ]
    lines += [f"--{_BOUNDARY}--".encode(), b""]
    return b"\r\n".join(lines)


class TestJsonRouteBodyCap:
    """An oversized body on a JSON-only route is refused with 413."""

    def test_oversized_body_on_put_settings_is_capped(self, capped_client: TestClient) -> None:
        """BEHAVIOUR CHANGE — PUT /v1/settings used to read any body unbounded.

        Why: PUT /v1/settings takes a Pydantic body, so FastAPI buffered the
             whole request into memory before the route ever ran. Nothing about
             a settings update needs megabytes; the cap the rest of the API
             already enforces now applies here too.
        What: PUTs a ~2 MiB body (valid settings plus padding under an ignored
             key) under a 1 MiB cap.
        Test: Assert 413 and that the detail names the knob. Against HEAD this
             returns 200 — the update is applied after the whole body is read.
        """
        resp = capped_client.put(
            "/v1/settings", json={"keep_warm": False, "padding": _OVERSIZED_PADDING}
        )
        assert resp.status_code == 413, resp.text
        assert "XGEN_API_MAX_UPLOAD_MB" in resp.json()["detail"]

    def test_oversized_body_on_post_infographic_is_capped(self, capped_client: TestClient) -> None:
        """BEHAVIOUR CHANGE — POST /v1/infographic used to read any body unbounded.

        Why: The second of the six routes, verified independently so the cap is
             shown to come from the route class rather than from anything
             specific to the settings router.
        What: POSTs a ~2 MiB JSON body under a 1 MiB cap.
        Test: Assert 413. Against HEAD this is answered only after every byte has
             been buffered.
        """
        resp = capped_client.post(
            "/v1/infographic", json={"prompt": "the water cycle", "padding": _OVERSIZED_PADDING}
        )
        assert resp.status_code == 413, resp.text

    def test_oversized_body_on_post_style_templates_is_capped(
        self, capped_client: TestClient
    ) -> None:
        """BEHAVIOUR CHANGE — POST /v1/style/templates used to read any body unbounded.

        Why: The template-authoring routes accept free-form instruction text, so
             they are the likeliest of the six to be handed a large body by
             accident. They are capped by the same rule as the rest.
        What: POSTs a ~2 MiB body under a 1 MiB cap.
        Test: Assert 413.
        """
        resp = capped_client.post(
            "/v1/style/templates",
            json={"name": "cap-test", "instruction": _OVERSIZED_PADDING},
        )
        assert resp.status_code == 413, resp.text

    def test_chunked_oversized_body_on_put_settings_is_capped(
        self, capped_client: TestClient
    ) -> None:
        """BEHAVIOUR CHANGE — a length-less body is bounded during the read, not after.

        Why: A Content-Length check is only as honest as the header the client
             sends; `Transfer-Encoding: chunked` sends no length at all. That is
             the same defeat-by-one-header shape 038b185 fixed on /v1/generate
             with _read_body_bounded, and it must hold here too — otherwise the
             cap is bypassed by omitting a header.
        What: Streams a ~2 MiB body from a generator, which makes httpx send it
             chunked with no Content-Length.
        Test: Assert no Content-Length was sent (otherwise this would test the
             declared-length guard by accident) and assert 413.
        """
        payload = json.dumps({"keep_warm": False, "padding": _OVERSIZED_PADDING}).encode()

        def _stream() -> Iterator[bytes]:
            for i in range(0, len(payload), 64 * 1024):
                yield payload[i : i + 64 * 1024]

        resp = capped_client.put(
            "/v1/settings", content=_stream(), headers={"Content-Type": "application/json"}
        )
        assert "content-length" not in {k.lower() for k in resp.request.headers}
        assert resp.status_code == 413, resp.text

    def test_ordinary_settings_put_still_succeeds(self, capped_client: TestClient) -> None:
        """CONTROL (not a regression guard) — passes against HEAD too.

        Why: Capping these routes is only correct if an ordinary request is
             untouched. This is the half that must NOT move: the body is still
             parsed, validated and applied by FastAPI exactly as before, because
             the change bounds the READ and nothing else.
        What: An ordinary small PUT under the same 1 MiB cap, then a GET to
             confirm it was persisted.
        Test: Assert 200 and that the value round-trips.
        """
        resp = capped_client.put("/v1/settings", json={"idle_ttl_seconds": 60})
        assert resp.status_code == 200, resp.text
        assert capped_client.get("/v1/settings").json()["idle_ttl_seconds"] == 60

    def test_ordinary_infographic_post_still_succeeds(self, capped_client: TestClient) -> None:
        """CONTROL (not a regression guard) — passes against HEAD too.

        Why: Same as above for a job-submitting route: the queued job id proves
             the body reached the endpoint intact after the bounded read.
        What: An ordinary small POST under the same 1 MiB cap.
        Test: Assert 200 and a job id.
        """
        resp = capped_client.post("/v1/infographic", json={"prompt": "the water cycle"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["job_id"]

    def test_invalid_body_still_gets_its_ordinary_422(self, capped_client: TestClient) -> None:
        """CONTROL (not a regression guard) — passes against HEAD too.

        Why: Guards the wrong fix. Parsing the body ourselves instead of letting
             FastAPI do it would have changed the 422 payload shape for every one
             of these routes; bounding only the read keeps FastAPI's own
             validation error exactly as it was.
        What: POSTs an invalid body (missing the required prompt).
        Test: Assert 422 and FastAPI's list-shaped detail located at "body".
        """
        resp = capped_client.post("/v1/infographic", json={})
        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        assert isinstance(detail, list)
        assert detail[0]["loc"][0] == "body"


class TestJsonRouteIsNeverBlamedOnCasing:
    """A JSON-only route must never answer 415 "your media type casing is wrong"."""

    def test_odd_cased_multipart_on_json_only_route_is_not_415(
        self, capped_client: TestClient
    ) -> None:
        """CONTROL (not a regression guard) — passes against HEAD too.

        Why: This is the reason the six routes were left uncapped by 038b185 and
             the reason the guard had to be SPLIT before capping them. The cap
             used to be welded to _reject_odd_cased_multipart, so mounting it
             here would have answered "unsupported Content-Type casing" on a
             route that does not accept multipart in ANY casing — a brand-new
             false diagnosis of exactly the #113 kind. It cannot evidence the
             split (HEAD mounts no guard here at all), so it is labelled a
             control: it is what fails if the cap is ever mounted with the 415
             still attached.
        What: POSTs an odd-cased multipart body to /v1/infographic, a JSON-only
             route.
        Test: Assert the route's ordinary wrong-content-type 422, and
             specifically never 415.
        """
        resp = capped_client.post(
            "/v1/infographic",
            content=_raw_multipart({"prompt": "the water cycle"}),
            headers={"Content-Type": f"MULTIPART/FORM-DATA; boundary={_BOUNDARY}"},
        )
        assert resp.status_code != 415, resp.text
        assert resp.status_code == 422, resp.text

    def test_odd_cased_multipart_on_json_only_route_is_still_capped(
        self, capped_client: TestClient
    ) -> None:
        """BEHAVIOUR CHANGE — the cap is content-type blind on these routes too.

        Why: The cap must be over-inclusive (anything it declines to cap is read
             unbounded), so declaring a media type the route does not accept must
             not be a way to buy an unbounded read.
        What: POSTs a ~2 MiB body to /v1/infographic under an odd-cased multipart
             media type.
        Test: Assert 413 (not 415, not 422) — refused for being oversized.
        """
        resp = capped_client.post(
            "/v1/infographic",
            content=_raw_multipart({"prompt": _OVERSIZED_PADDING}),
            headers={"Content-Type": f"MULTIPART/FORM-DATA; boundary={_BOUNDARY}"},
        )
        assert resp.status_code == 413, resp.text
