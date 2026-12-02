"""Tests for POST /v1/style/apply and GET/POST/PUT/DELETE /v1/style/templates.

Why: Verifies the "Apply Style" REST surface end-to-end — multipart upload,
     trusted server-local-path mode (gated by api_allow_local_paths), job
     submission through the SAME single-worker queue as /v1/generate and
     /v1/develop, and the template CRUD routes (user-tier only) — entirely
     OFFLINE (no mflux, no network). Mirrors tests/test_develop_api.py's
     fixture and synchronisation style (JobManager.wait_for_job(), never
     arbitrary sleeps).
What: Style-apply job tests monkeypatch xgen.api.jobs._style_seam with a fake
     that writes a tiny output file and returns an ImageResult, mirroring the
     _develop_seam pattern in tests/test_develop_api.py. Template CRUD tests
     monkeypatch pathlib.Path.home so save/delete only ever touch a temp
     directory, never the real ~/Library/Application Support/xflux/style-templates.
Test: See individual test docstrings.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.config import AppConfig
from xgen.models import ImageResult

# A minimal valid 1x1 PNG so result_path.exists() checks and FileResponse work.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx"
    b"\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_app(tmp_path: Path, **config_overrides: object) -> TestClient:
    """Build a TestClient with an isolated tmp output/scratch dir."""
    from xgen.api import create_app

    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path / "output",
        develop_scratch_dir=tmp_path / "scratch",
        organize_by_date=False,
        api_serve_lightbox=False,
        **config_overrides,  # type: ignore[arg-type]
    )
    app = create_app(cfg)
    return TestClient(app)


@pytest.fixture()
def _fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Redirect ~/Library/Application Support/xflux/style-templates to a temp dir for CRUD tests.

    Why: save_style_template/delete_style_template always target
         xgen.paths.style_templates_dir(), i.e.
         Path.home() / "Library" / "Application Support" / "xflux" /
         "style-templates" — this must never touch a developer's real home
         directory during tests.
    """
    fake_home = tmp_path / "fakehome"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.delenv("XGEN_SUPPORT_DIR", raising=False)
    yield fake_home


def _support_style_templates_dir(fake_home: Path) -> Path:
    """Return the Application Support style-templates dir under a fake home."""
    return fake_home / "Library" / "Application Support" / "xflux" / "style-templates"


def _make_fake_style_seam(out_dir: Path):
    """Return a fake _style_seam that writes a real tiny file and records calls."""
    calls: list[object] = []

    def _fake(req: object, config: AppConfig, **_kwargs: object) -> ImageResult:
        calls.append(req)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "result.png"
        out_path.write_bytes(_TINY_PNG)
        return ImageResult(
            path=out_path,
            prompt="stub",
            seed=1,
            model="dev-kontext",
            steps=28,
            guidance=2.8,
            width=64,
            height=64,
        )

    _fake.calls = calls  # type: ignore[attr-defined]
    return _fake


# ---------------------------------------------------------------------------
# GET /v1/style/templates and /v1/style/templates/{name}
# ---------------------------------------------------------------------------


def test_get_style_templates_list_returns_builtins(tmp_path: Path) -> None:
    """GET /v1/style/templates returns at least the 3 built-in templates."""
    client = _make_app(tmp_path)
    resp = client.get("/v1/style/templates")
    assert resp.status_code == 200, resp.text
    names = {t["name"] for t in resp.json()}
    assert "pen-ink-crosshatch-portrait" in names
    assert "watercolor-portrait" in names
    assert "vintage-comic-ink" in names


def test_get_style_template_detail(tmp_path: Path) -> None:
    """GET /v1/style/templates/{name} returns the full resolved detail."""
    client = _make_app(tmp_path)
    resp = client.get("/v1/style/templates/pen-ink-crosshatch-portrait")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["model"] == "dev-kontext"
    assert data["instruction"].strip()
    assert data["source_root"] == "builtin"


def test_get_style_template_detail_404(tmp_path: Path) -> None:
    """GET /v1/style/templates/{unknown} returns 404."""
    client = _make_app(tmp_path)
    resp = client.get("/v1/style/templates/nonexistent-xyz")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# POST /v1/style/apply — request validation
# ---------------------------------------------------------------------------


def test_post_style_apply_missing_source_is_422(tmp_path: Path) -> None:
    """POST /v1/style/apply with neither file nor source_path -> 422."""
    client = _make_app(tmp_path)
    resp = client.post(
        "/v1/style/apply",
        data={"spec": '{"template_name": "pen-ink-crosshatch-portrait"}'},
    )
    assert resp.status_code == 422


def test_post_style_apply_unknown_template_is_422(tmp_path: Path) -> None:
    """POST /v1/style/apply with an unknown template_name -> 422, no job queued."""
    client = _make_app(tmp_path)
    source = tmp_path / "src.png"
    source.write_bytes(_TINY_PNG)
    with source.open("rb") as fh:
        resp = client.post(
            "/v1/style/apply",
            data={"spec": '{"template_name": "does-not-exist"}'},
            files={"file": ("src.png", fh, "image/png")},
        )
    assert resp.status_code == 422
    assert "does-not-exist" in resp.text


def test_post_style_apply_invalid_spec_json_is_422(tmp_path: Path) -> None:
    """POST /v1/style/apply with malformed 'spec' JSON -> 422."""
    client = _make_app(tmp_path)
    resp = client.post("/v1/style/apply", data={"spec": "{not json"})
    assert resp.status_code == 422


def test_post_style_apply_source_path_rejected_without_allow_local_paths(tmp_path: Path) -> None:
    """A bare source_path is rejected (403) when api_allow_local_paths is False (the default)."""
    client = _make_app(tmp_path, api_allow_local_paths=False)
    source = tmp_path / "src.png"
    source.write_bytes(_TINY_PNG)
    resp = client.post(
        "/v1/style/apply",
        data={
            "spec": (
                f'{{"template_name": "pen-ink-crosshatch-portrait", "source_path": "{source}"}}'
            )
        },
    )
    assert resp.status_code == 403


# ---------------------------------------------------------------------------
# POST /v1/style/apply — full job lifecycle (monkeypatched seam)
# ---------------------------------------------------------------------------


def test_post_style_apply_multipart_upload_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multipart upload -> job submit -> status -> result (PNG)."""
    import xgen.api.jobs as jobs_mod

    fake_seam = _make_fake_style_seam(tmp_path / "results")
    monkeypatch.setattr(jobs_mod, "_style_seam", fake_seam)

    client = _make_app(tmp_path)
    source = tmp_path / "src.png"
    source.write_bytes(_TINY_PNG)

    with source.open("rb") as fh:
        resp = client.post(
            "/v1/style/apply",
            data={"spec": '{"template_name": "pen-ink-crosshatch-portrait"}'},
            files={"file": ("src.png", fh, "image/png")},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]
    assert resp.json()["status"] == "queued"

    manager = client.app.state.manager
    job = manager.wait_for_job(job_id, timeout=5.0)
    assert job is not None
    assert job.status == "succeeded", job.error

    status_resp = client.get(f"/v1/jobs/{job_id}")
    assert status_resp.status_code == 200
    assert status_resp.json()["kind"] == "style"
    assert status_resp.json()["result_available"] is True

    result_resp = client.get(f"/v1/jobs/{job_id}/result")
    assert result_resp.status_code == 200
    assert result_resp.content == _TINY_PNG

    # The uploaded scratch copy must be resolved to a source_path on the
    # request the seam actually received.
    assert fake_seam.calls, "seam was never called"  # type: ignore[attr-defined]
    assert fake_seam.calls[0].source_path is not None  # type: ignore[attr-defined]


def test_post_style_apply_trusted_source_path_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trusted server-local source_path is accepted when api_allow_local_paths=True."""
    import xgen.api.jobs as jobs_mod

    fake_seam = _make_fake_style_seam(tmp_path / "results")
    monkeypatch.setattr(jobs_mod, "_style_seam", fake_seam)

    client = _make_app(tmp_path, api_allow_local_paths=True)
    source = tmp_path / "src.png"
    source.write_bytes(_TINY_PNG)

    resp = client.post(
        "/v1/style/apply",
        data={
            "spec": (
                f'{{"template_name": "pen-ink-crosshatch-portrait", "source_path": "{source}"}}'
            )
        },
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]

    manager = client.app.state.manager
    job = manager.wait_for_job(job_id, timeout=5.0)
    assert job is not None
    assert job.status == "succeeded", job.error
    assert fake_seam.calls[0].source_path == source  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Template CRUD (user tier only)
# ---------------------------------------------------------------------------


def test_create_style_template(tmp_path: Path, _fake_home: Path) -> None:
    """POST /v1/style/templates creates a user-tier template."""
    client = _make_app(tmp_path)
    resp = client.post(
        "/v1/style/templates",
        json={"name": "api-created", "instruction": "draw it as ink art"},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["source_root"] == "global"
    assert data["model"] == "dev-kontext"

    saved = _support_style_templates_dir(_fake_home) / "api-created" / "template.yaml"
    assert saved.is_file()


def test_create_style_template_invalid_instruction_is_422(tmp_path: Path, _fake_home: Path) -> None:
    """POST /v1/style/templates with a whitespace-only instruction -> 422."""
    client = _make_app(tmp_path)
    resp = client.post(
        "/v1/style/templates",
        json={"name": "bad", "instruction": "   "},
    )
    assert resp.status_code == 422


def test_update_style_template_forces_url_name(tmp_path: Path, _fake_home: Path) -> None:
    """PUT /v1/style/templates/{name} uses the URL name even if body.name differs."""
    client = _make_app(tmp_path)
    resp = client.put(
        "/v1/style/templates/url-name",
        json={"name": "body-name-ignored", "instruction": "draw it as ink art"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["name"] == "url-name"

    saved = _support_style_templates_dir(_fake_home) / "url-name" / "template.yaml"
    assert saved.is_file()
    not_saved = _support_style_templates_dir(_fake_home) / "body-name-ignored"
    assert not not_saved.exists()


def test_delete_style_template_user_tier(tmp_path: Path, _fake_home: Path) -> None:
    """DELETE removes a user-tier template; a subsequent GET 404s."""
    client = _make_app(tmp_path)
    client.post(
        "/v1/style/templates",
        json={"name": "to-delete", "instruction": "draw it as ink art"},
    )
    resp = client.delete("/v1/style/templates/to-delete")
    assert resp.status_code == 204

    get_resp = client.get("/v1/style/templates/to-delete")
    assert get_resp.status_code == 404


def test_delete_style_template_builtin_forbidden(tmp_path: Path, _fake_home: Path) -> None:
    """DELETE on a built-in template is rejected with 403 — only user-tier templates are mutable."""
    client = _make_app(tmp_path)
    resp = client.delete("/v1/style/templates/pen-ink-crosshatch-portrait")
    assert resp.status_code == 403


def test_delete_style_template_unknown_is_404(tmp_path: Path, _fake_home: Path) -> None:
    """DELETE on an unknown template name -> 404."""
    client = _make_app(tmp_path)
    resp = client.delete("/v1/style/templates/never-existed-xyz")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /v1/style/templates/{name}/thumbnail
# ---------------------------------------------------------------------------


def test_get_style_template_thumbnail_builtin_returns_bytes(tmp_path: Path) -> None:
    """GET .../thumbnail for the builtin template with a real reference_thumbnail -> 200 PNG."""
    from xgen.styles.loader import find_style_template

    client = _make_app(tmp_path)
    resolved = find_style_template("pen-ink-crosshatch-portrait")
    assert resolved is not None and resolved.reference_thumbnail is not None

    resp = client.get("/v1/style/templates/pen-ink-crosshatch-portrait/thumbnail")
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "image/png"
    assert resp.content == resolved.reference_thumbnail.read_bytes()


def test_get_style_template_thumbnail_no_thumbnail_is_404(tmp_path: Path) -> None:
    """GET .../thumbnail for a template with neither asset -> 404."""
    client = _make_app(tmp_path)
    resp = client.get("/v1/style/templates/watercolor-portrait/thumbnail")
    assert resp.status_code == 404


def test_get_style_template_thumbnail_unknown_template_is_404(tmp_path: Path) -> None:
    """GET .../thumbnail for an unknown template name -> 404."""
    client = _make_app(tmp_path)
    resp = client.get("/v1/style/templates/nonexistent-xyz/thumbnail")
    assert resp.status_code == 404


def test_get_style_template_thumbnail_user_tier_roundtrip(tmp_path: Path, _fake_home: Path) -> None:
    """A user-tier template's own thumbnail is served, and the file matches what was written."""
    client = _make_app(tmp_path)
    tpl_dir = _support_style_templates_dir(_fake_home) / "with-thumb"
    tpl_dir.mkdir(parents=True)
    (tpl_dir / "thumb.png").write_bytes(_TINY_PNG)

    resp = client.post(
        "/v1/style/templates",
        json={
            "name": "with-thumb",
            "instruction": "draw it as ink art",
            "reference_thumbnail": "thumb.png",
        },
    )
    assert resp.status_code == 201, resp.text

    thumb_resp = client.get("/v1/style/templates/with-thumb/thumbnail")
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"] == "image/png"
    assert thumb_resp.content == _TINY_PNG


def test_get_style_template_thumbnail_path_traversal_is_404(
    tmp_path: Path, _fake_home: Path
) -> None:
    """A reference_thumbnail crafted to escape the template dir via '..' never serves the escaped file."""
    import os

    import xgen.styles.loader as loader_mod

    secret = tmp_path / "secret.png"
    secret.write_bytes(_TINY_PNG)

    tpl_dir = _support_style_templates_dir(_fake_home) / "escapee"
    tpl_dir.mkdir(parents=True)
    escape_relpath = os.path.relpath(secret, tpl_dir)
    assert not Path(escape_relpath).is_absolute()  # sanity: still passes the schema's own guard
    yaml_text = (
        f'name: escapee\ninstruction: draw it as ink art\nreference_thumbnail: "{escape_relpath}"\n'
    )
    (tpl_dir / loader_mod.TEMPLATE_FILENAME).write_text(yaml_text, encoding="utf-8")

    client = _make_app(tmp_path)
    resp = client.get("/v1/style/templates/escapee/thumbnail")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Edit round-trip: GET detail -> PUT unchanged reference_thumbnail_relative
# ---------------------------------------------------------------------------


def test_style_template_edit_roundtrip_preserves_thumbnail(
    tmp_path: Path, _fake_home: Path
) -> None:
    """GET detail's reference_thumbnail_relative, PUT it back unchanged, thumbnail survives."""
    client = _make_app(tmp_path)
    tpl_dir = _support_style_templates_dir(_fake_home) / "roundtrip"
    tpl_dir.mkdir(parents=True)
    (tpl_dir / "preview.png").write_bytes(_TINY_PNG)

    create_resp = client.post(
        "/v1/style/templates",
        json={
            "name": "roundtrip",
            "instruction": "draw it as ink art",
            "reference_thumbnail": "preview.png",
        },
    )
    assert create_resp.status_code == 201, create_resp.text

    detail_resp = client.get("/v1/style/templates/roundtrip")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["reference_thumbnail_relative"] == "preview.png"
    # The absolute field must NOT be usable as the PUT body value.
    assert detail["reference_thumbnail_relative"] != detail["reference_thumbnail"]

    put_resp = client.put(
        "/v1/style/templates/roundtrip",
        json={
            "name": "roundtrip",
            "instruction": "draw it as ink art, updated",
            "reference_thumbnail": detail["reference_thumbnail_relative"],
        },
    )
    assert put_resp.status_code == 200, put_resp.text

    after_resp = client.get("/v1/style/templates/roundtrip")
    assert after_resp.status_code == 200
    after = after_resp.json()
    assert after["reference_thumbnail_relative"] == "preview.png"
    assert after["instruction"] == "draw it as ink art, updated"

    thumb_resp = client.get("/v1/style/templates/roundtrip/thumbnail")
    assert thumb_resp.status_code == 200
    assert thumb_resp.content == _TINY_PNG
