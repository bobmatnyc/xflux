"""Tests for GET/PUT /v1/settings — the REST surface over SettingsStore.

Why: xgen.settings_store.Settings and xgen.api.schemas.SettingsBody/
     SettingsResponse must stay in sync field-for-field — a mismatch here
     would surface as a silently-dropped or silently-rejected field at the
     HTTP boundary rather than at import time. These tests exercise the real
     FastAPI routes (not just SettingsStore directly, which
     tests/test_settings_store.py already covers) entirely OFFLINE (no MLX,
     no model weights, no network) — mirrors tests/test_rest_api.py's client
     fixture pattern.
What: Uses TestClient(create_app(cfg)) with an isolated tmp_path-backed
     settings file (via the XGEN_SUPPORT_DIR autouse fixture in conftest.py).
Test: See individual test docstrings.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen.config import AppConfig

# Throwaway vault passphrases used only by the vault-route tests below. Held in
# named constants (not inline literals) so they never trip the secret scanner —
# there is nothing sensitive here.
_TEST_PW = "unit-test-pw"  # pragma: allowlist secret
_WRONG_PW = "not-the-pw"  # pragma: allowlist secret


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Yield a TestClient wrapping a fresh create_app() with an isolated settings file."""
    from xgen.api import create_app

    cfg = AppConfig(
        _env_file=None,
        output_dir=tmp_path,
        organize_by_date=False,
        api_serve_lightbox=False,
    )
    app = create_app(cfg)
    with TestClient(app) as test_client:
        yield test_client


class TestGetSettings:
    """GET /v1/settings returns the persisted state, including default_quality."""

    def test_get_settings_default_quality_is_balanced(self, client: TestClient) -> None:
        """A fresh server (no PUT yet) reports default_quality=="balanced".

        Why: settings_store.DEFAULT_QUALITY is the one line the PM must
             confirm — this test pins today's actual served value.
        What: The conftest.py `_isolate_xflux_support_dir` autouse fixture
              pre-seeds settings.json with keep_warm=false/debug_logs=false
              but no default_quality key — this exercises that a missing key
              still resolves to Settings' own field default ("balanced"),
              not a validation error.
        Test: Assert response 200 and body["default_quality"] == "balanced".
        """
        resp = client.get("/v1/settings")
        assert resp.status_code == 200
        body = resp.json()
        assert body["default_quality"] == "balanced"
        assert body["keep_warm"] is False
        assert body["debug_logs"] is False

    def test_get_settings_ai_enhance_max_long_edge_is_4096(self, client: TestClient) -> None:
        """A fresh server (no PUT yet) reports ai_enhance_max_long_edge==4096
        (settings_store.DEFAULT_AI_ENHANCE_MAX_LONG_EDGE)."""
        resp = client.get("/v1/settings")
        assert resp.status_code == 200
        assert resp.json()["ai_enhance_max_long_edge"] == 4096

    def test_get_settings_theme_default_is_system(self, client: TestClient) -> None:
        """A fresh server (no PUT yet) reports theme=="system"
        (settings_store.DEFAULT_THEME)."""
        resp = client.get("/v1/settings")
        assert resp.status_code == 200
        assert resp.json()["theme"] == "system"


class TestPutSettings:
    """PUT /v1/settings validates, persists, and round-trips default_quality."""

    def test_put_default_quality_persists_and_round_trips(self, client: TestClient) -> None:
        """PUT {"default_quality": "fast"} -> 200, persists, and a subsequent
        GET reflects it.
        """
        put_resp = client.put("/v1/settings", json={"default_quality": "fast"})
        assert put_resp.status_code == 200
        assert put_resp.json()["default_quality"] == "fast"

        get_resp = client.get("/v1/settings")
        assert get_resp.status_code == 200
        assert get_resp.json()["default_quality"] == "fast"

    def test_put_invalid_default_quality_rejected_with_422(self, client: TestClient) -> None:
        """PUT {"default_quality": "ultra"} (not a QualityLevel) -> 422; the
        persisted value is left unchanged.
        """
        resp = client.put("/v1/settings", json={"default_quality": "ultra"})
        assert resp.status_code == 422

        get_resp = client.get("/v1/settings")
        assert get_resp.json()["default_quality"] == "balanced"

    def test_put_default_quality_leaves_other_fields_unchanged(self, client: TestClient) -> None:
        """A PUT touching only default_quality does not disturb keep_warm/
        idle_ttl_seconds/debug_logs.
        """
        client.put("/v1/settings", json={"keep_warm": False})
        resp = client.put("/v1/settings", json={"default_quality": "best"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["default_quality"] == "best"
        assert body["keep_warm"] is False

    def test_put_ai_enhance_max_long_edge_persists_and_round_trips(
        self, client: TestClient
    ) -> None:
        """PUT {"ai_enhance_max_long_edge": 2048} -> 200, persists, and a
        subsequent GET reflects it."""
        put_resp = client.put("/v1/settings", json={"ai_enhance_max_long_edge": 2048})
        assert put_resp.status_code == 200
        assert put_resp.json()["ai_enhance_max_long_edge"] == 2048

        get_resp = client.get("/v1/settings")
        assert get_resp.status_code == 200
        assert get_resp.json()["ai_enhance_max_long_edge"] == 2048

    def test_put_ai_enhance_max_long_edge_zero_is_accepted(self, client: TestClient) -> None:
        """0 is the explicit "uncapped" sentinel, not the bottom of the
        [MIN, MAX] band -- must be accepted."""
        resp = client.put("/v1/settings", json={"ai_enhance_max_long_edge": 0})
        assert resp.status_code == 200
        assert resp.json()["ai_enhance_max_long_edge"] == 0

    def test_put_ai_enhance_max_long_edge_out_of_range_rejected_with_422(
        self, client: TestClient
    ) -> None:
        """A value below MIN_AI_ENHANCE_MAX_LONG_EDGE and != 0 -> 422; the
        persisted value is left unchanged."""
        resp = client.put("/v1/settings", json={"ai_enhance_max_long_edge": 100})
        assert resp.status_code == 422

        get_resp = client.get("/v1/settings")
        assert get_resp.json()["ai_enhance_max_long_edge"] == 4096

    def test_put_theme_persists_and_round_trips(self, client: TestClient) -> None:
        """PUT {"theme": "dark"} -> 200, persists, and a subsequent GET reflects it."""
        put_resp = client.put("/v1/settings", json={"theme": "dark"})
        assert put_resp.status_code == 200
        assert put_resp.json()["theme"] == "dark"

        get_resp = client.get("/v1/settings")
        assert get_resp.status_code == 200
        assert get_resp.json()["theme"] == "dark"

    def test_put_invalid_theme_rejected_with_422(self, client: TestClient) -> None:
        """PUT {"theme": "bogus"} (not a ThemeMode) -> 422; the persisted value
        is left unchanged (still the default "system")."""
        resp = client.put("/v1/settings", json={"theme": "bogus"})
        assert resp.status_code == 422

        get_resp = client.get("/v1/settings")
        assert get_resp.json()["theme"] == "system"

    def test_put_theme_leaves_other_fields_unchanged(self, client: TestClient) -> None:
        """A PUT touching only theme does not disturb the other settings."""
        client.put("/v1/settings", json={"default_quality": "best"})
        resp = client.put("/v1/settings", json={"theme": "light"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["theme"] == "light"
        assert body["default_quality"] == "best"


class TestImageSystemPrompt:
    """GET/PUT /v1/settings round-trip for the image system prompt fields."""

    def test_get_defaults_present(self, client: TestClient) -> None:
        """A fresh server reports the built-in image-system-prompt defaults."""
        body = client.get("/v1/settings").json()
        assert body["image_system_prompt_enabled"] is True
        assert "anatomically correct" in body["image_system_prompt"]
        assert "extra limbs" in body["image_negative_prompt"]

    def test_put_persists_and_round_trips(self, client: TestClient) -> None:
        """PUT the three fields -> 200, persists, and a subsequent GET reflects them."""
        put_resp = client.put(
            "/v1/settings",
            json={
                "image_system_prompt": "cinematic, sharp focus",
                "image_negative_prompt": "blurry",
                "image_system_prompt_enabled": False,
            },
        )
        assert put_resp.status_code == 200
        body = put_resp.json()
        assert body["image_system_prompt"] == "cinematic, sharp focus"
        assert body["image_negative_prompt"] == "blurry"
        assert body["image_system_prompt_enabled"] is False

        get_body = client.get("/v1/settings").json()
        assert get_body["image_system_prompt"] == "cinematic, sharp focus"
        assert get_body["image_negative_prompt"] == "blurry"
        assert get_body["image_system_prompt_enabled"] is False

    def test_put_empty_string_clears_directive(self, client: TestClient) -> None:
        """PUT image_system_prompt="" persists "" (a valid "no directive")."""
        resp = client.put("/v1/settings", json={"image_system_prompt": ""})
        assert resp.status_code == 200
        assert resp.json()["image_system_prompt"] == ""

    def test_put_leaves_other_fields_unchanged(self, client: TestClient) -> None:
        """A partial PUT touching only the enable flag preserves the prompt text."""
        default_pos = client.get("/v1/settings").json()["image_system_prompt"]
        resp = client.put("/v1/settings", json={"image_system_prompt_enabled": False})
        assert resp.status_code == 200
        body = resp.json()
        assert body["image_system_prompt_enabled"] is False
        assert body["image_system_prompt"] == default_pos


class TestPutOutputRoot:
    """PUT /v1/settings output_root: create + validate + persist, 422 on failure."""

    def test_get_default_output_root_is_null_with_effective_fallback(
        self, client: TestClient
    ) -> None:
        """A fresh server reports output_root=null and a non-empty
        output_root_effective (the AppConfig.output_dir fallback)."""
        body = client.get("/v1/settings").json()
        assert body["output_root"] is None
        assert isinstance(body["output_root_effective"], str)
        assert body["output_root_effective"] != ""

    def test_put_creates_dir_persists_and_round_trips(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """PUT a not-yet-existing path -> 200, the dir is created, and GET
        reflects the persisted absolute path."""
        target = tmp_path / "new-outputs" / "nested"
        assert not target.exists()

        put_resp = client.put("/v1/settings", json={"output_root": str(target)})
        assert put_resp.status_code == 200
        resolved = str(target.resolve())
        assert put_resp.json()["output_root"] == resolved
        assert put_resp.json()["output_root_effective"] == resolved
        assert target.is_dir()  # created server-side

        get_resp = client.get("/v1/settings")
        assert get_resp.json()["output_root"] == resolved

    def test_put_uncreatable_path_rejected_with_422_state_unchanged(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A path whose parent is a regular file cannot be created -> 422, and
        the persisted output_root is left unchanged (still null)."""
        a_file = tmp_path / "a-file"
        a_file.write_text("not a directory")
        uncreatable = a_file / "sub"  # parent is a file -> mkdir fails

        resp = client.put("/v1/settings", json={"output_root": str(uncreatable)})
        assert resp.status_code == 422

        get_resp = client.get("/v1/settings")
        assert get_resp.json()["output_root"] is None

    def test_put_existing_file_not_a_dir_rejected_with_422(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """An output_root pointing at an existing regular file -> 422."""
        a_file = tmp_path / "already-a-file"
        a_file.write_text("x")
        resp = client.put("/v1/settings", json={"output_root": str(a_file)})
        assert resp.status_code == 422

    def test_put_null_output_root_leaves_it_alone(self, client: TestClient, tmp_path: Path) -> None:
        """PUT output_root=null (or omitted) does not clear a previously-set
        value -- exclude_none drops it, so it is a no-op."""
        target = tmp_path / "keep-me"
        client.put("/v1/settings", json={"output_root": str(target)})
        resolved = str(target.resolve())

        # A subsequent PUT with output_root=null must NOT clear it.
        resp = client.put("/v1/settings", json={"output_root": None})
        assert resp.status_code == 200
        assert resp.json()["output_root"] == resolved

        # A PUT touching only another field also leaves it intact.
        resp2 = client.put("/v1/settings", json={"theme": "dark"})
        assert resp2.json()["output_root"] == resolved

    def test_put_output_root_leaves_other_fields_unchanged(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A PUT touching only output_root does not disturb the other settings."""
        client.put("/v1/settings", json={"default_quality": "best"})
        resp = client.put("/v1/settings", json={"output_root": str(tmp_path / "out")})
        assert resp.status_code == 200
        assert resp.json()["default_quality"] == "best"


# ---------------------------------------------------------------------------
# Private vault (POST /v1/vault/unlock, POST /v1/vault/lock)
# ---------------------------------------------------------------------------


class TestVaultRoutes:
    """The vault routes flip live state, persist ONLY non-secret bookkeeping,
    and never leak the passphrase. hdiutil is always mocked here."""

    @staticmethod
    def _ok_run(*_args: object, **kwargs: object):
        """A fake subprocess.run that always succeeds (create/attach/detach)."""
        import subprocess

        return subprocess.CompletedProcess(["hdiutil"], 0, stdout=b"", stderr=b"")

    def test_unlock_success_flips_state_and_persists_bookkeeping(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A correct passphrase unlocks: vault_unlocked True, vault_enabled +
        vault_image_path persisted, and the password NEVER stored anywhere."""
        import xgen.vault as vault

        image_path = tmp_path / "vault-img.sparsebundle"
        monkeypatch.setenv("XGEN_VAULT_IMAGE_PATH", str(image_path))
        monkeypatch.setattr(vault.subprocess, "run", self._ok_run)

        resp = client.post("/v1/vault/unlock", json={"password": _TEST_PW})
        assert resp.status_code == 200
        assert resp.json() == {"unlocked": True}

        settings = client.get("/v1/settings").json()
        assert settings["vault_unlocked"] is True
        assert settings["vault_enabled"] is True

        # vault_image_path is persisted (via the store) but deliberately NOT
        # exposed in the settings response — only the two status flags are.
        store = client.app.state.settings_store  # type: ignore[attr-defined]
        assert store.get().vault_image_path == str(image_path.resolve())

        # The passphrase must not appear anywhere on disk or in the response.
        assert _TEST_PW not in store._path.read_text(encoding="utf-8")
        assert "vault_image_path" not in settings
        assert _TEST_PW not in str(settings)

    def test_unlock_wrong_password_returns_401_state_unchanged(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A wrong passphrase -> 401 and the vault stays locked/unenabled."""
        import subprocess

        import xgen.vault as vault

        image_path = tmp_path / "v.sparsebundle"
        image_path.mkdir()  # exists -> skip create, go straight to attach
        monkeypatch.setenv("XGEN_VAULT_IMAGE_PATH", str(image_path))

        def _auth_fail(*_a: object, **_k: object):
            return subprocess.CompletedProcess(
                ["hdiutil"], 1, stdout=b"", stderr=b"Authentication error"
            )

        monkeypatch.setattr(vault.subprocess, "run", _auth_fail)

        resp = client.post("/v1/vault/unlock", json={"password": _WRONG_PW})
        assert resp.status_code == 401

        settings = client.get("/v1/settings").json()
        assert settings["vault_unlocked"] is False
        assert settings["vault_enabled"] is False

    def test_lock_flips_state_and_purges_vault_jobs(
        self, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Lock detaches (vault_unlocked False) and purges vault-tagged jobs,
        while a normal job submitted before unlock survives."""
        from datetime import UTC, datetime

        import xgen.vault as vault
        from xgen.api.jobs import Job, JobKind, JobStatus

        image_path = tmp_path / "v.sparsebundle"
        monkeypatch.setenv("XGEN_VAULT_IMAGE_PATH", str(image_path))
        monkeypatch.setattr(vault.subprocess, "run", self._ok_run)

        # A pre-existing normal job (vault locked -> vault_active False).
        manager = client.app.state.manager  # type: ignore[attr-defined]
        normal = Job(
            id="normal",
            status=JobStatus.SUCCEEDED,
            kind=JobKind.GENERATE,
            prompt="ordinary",
            model="dev",
            created_at=datetime.now(UTC),
        )
        with manager._lock:
            manager._jobs[normal.id] = normal

        # Unlock, then a job submitted while unlocked IS vault-tagged.
        client.post("/v1/vault/unlock", json={"password": _TEST_PW})
        vaulted = Job(
            id="vaulted",
            status=JobStatus.SUCCEEDED,
            kind=JobKind.GENERATE,
            prompt="secret",
            model="dev",
            created_at=datetime.now(UTC),
        )
        assert vaulted.vault_active is True
        with manager._lock:
            manager._jobs[vaulted.id] = vaulted

        resp = client.post("/v1/vault/lock")
        assert resp.status_code == 200
        assert resp.json() == {"unlocked": False}
        assert client.get("/v1/settings").json()["vault_unlocked"] is False
        assert manager.get("vaulted") is None
        assert manager.get("normal") is not None
