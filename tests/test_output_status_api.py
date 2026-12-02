"""Tests for GET /v1/output/status — the proactive output-volume availability probe.

Why: The output root often lives on a removable volume (`/Volumes/<name>/...`).
     Until now the ONLY thing that knew the volume was gone was
     `ensure_output_dir_writable`, and it only ran at job-submission time — so the
     user composed a prompt, picked a model, tuned settings, pressed Generate, and
     THEN learned the disk was not there. The maintainer's instruction was "for
     volume access, just alert if not available", which is a request for the check
     to happen before the work, not a better error after it. This endpoint is the
     cheap server-side half of that: one call the UI can make on page load and on
     tab focus.
What: Asserts the endpoint's contract — the available/unavailable split, the
      machine-readable `reason` code, that it names the configured path AND the
      configured root, that it reuses the guard (so the proactive answer and the
      job-time answer can never disagree), and that probing does not create the
      directory it is probing.
Test: pytest tests/test_output_status_api.py — offline, no models, no network.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xgen import output_guard
from xgen.api.app import create_app
from xgen.config import AppConfig


@pytest.fixture()
def writable_config(tmp_path: Path) -> AppConfig:
    """An AppConfig whose output root is an ordinary writable tmp directory."""
    return AppConfig(
        _env_file=None,
        output_dir=tmp_path / "output",
        render_lock_path=tmp_path / "render.lock",
    )


class TestOutputStatusAvailable:
    """A writable output root reports available, with nothing to alert about."""

    def test_writable_root_reports_available(self, writable_config: AppConfig) -> None:
        """A writable configured root answers available=True and no message.

        Why: The banner must stay silent in the normal case. "Just alert if not
             available" means exactly that — a healthy volume produces no UI.
        What: GET /v1/output/status against a tmp output root.
        Test: 200, available is True, reason == 'ok', message is None.
        """
        client = TestClient(create_app(writable_config))
        resp = client.get("/v1/output/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["available"] is True
        assert body["reason"] == "ok"
        assert body["message"] is None

    def test_reports_the_configured_path_and_root(self, writable_config: AppConfig) -> None:
        """The response names both the directory probed and the configured root.

        Why: The alert has to name the ACTUAL configured path, and the thing the
             user changes on the Settings page is the ROOT, not the dated
             subdirectory a job would write into. Both are needed and both are
             free to report.
        What: GET /v1/output/status; compare against the config's own resolution.
        Test: path == cfg.get_output_dir('images'), root == cfg._resolve_output_base().
        """
        client = TestClient(create_app(writable_config))
        body = client.get("/v1/output/status").json()
        assert body["path"] == str(writable_config.get_output_dir("images"))
        assert body["root"] == str(writable_config._resolve_output_base())

    def test_probe_does_not_create_the_output_directory(
        self, writable_config: AppConfig, tmp_path: Path
    ) -> None:
        """Checking availability must not materialise the tree it is checking.

        Why: This endpoint is called on every page load and on a light interval.
             If it created directories it would litter a date-stamped empty tree
             just for being looked at — and on the failure this guard exists to
             prevent (#111), creating the tree on the boot disk IS the bug.
        What: GET /v1/output/status against a root that does not exist yet.
        Test: available is True and the output root is still absent afterwards.
        """
        client = TestClient(create_app(writable_config))
        assert client.get("/v1/output/status").json()["available"] is True
        assert not (tmp_path / "output").exists()


class TestOutputStatusUnavailable:
    """An unreachable output root reports unavailable with an actionable reason."""

    def _unmounted_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[AppConfig, Path]:
        """Point the output root at a /Volumes/<name> nothing claims is mounted."""
        volumes = tmp_path / "Volumes"
        volumes.mkdir()
        monkeypatch.setattr(output_guard, "_VOLUMES_ROOT", volumes)
        monkeypatch.setattr(output_guard, "_system_mount_points", lambda: frozenset())
        ghost = volumes / "Ghost" / "output"
        config = AppConfig(
            _env_file=None,
            output_dir=ghost,
            render_lock_path=tmp_path / "render.lock",
        )
        return config, ghost

    def test_unmounted_volume_reports_unavailable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An absent volume answers available=False with reason 'unmounted'.

        Why: This is the whole point — the UI learns the volume is gone without
             anyone having submitted a job.
        What: GET /v1/output/status with the output root on an absent volume.
        Test: 200 (a reachable server reporting an unreachable disk is not itself
              an error), available False, reason 'unmounted'.
        """
        config, _ghost = self._unmounted_config(tmp_path, monkeypatch)
        client = TestClient(create_app(config))
        resp = client.get("/v1/output/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["available"] is False
        assert body["reason"] == "unmounted"

    def test_message_names_the_volume_and_the_remedy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The message the banner shows names the volume and what to do about it.

        Why: An alert that says "output unavailable" and stops is a worse version
             of the failure it replaces. It has to name the concrete path and the
             concrete remedy.
        What: GET /v1/output/status on an absent volume; inspect `message`.
        Test: the volume name, the mount remedy and the Settings-page redirect all
              appear.
        """
        config, _ghost = self._unmounted_config(tmp_path, monkeypatch)
        client = TestClient(create_app(config))
        message = client.get("/v1/output/status").json()["message"]
        assert message is not None
        assert "Ghost" in message
        assert "mount" in message.lower()
        assert "Settings page" in message

    def test_reason_codes_are_machine_readable_not_prose(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The client branches on `reason`, never on the wording of `message`.

        Why: The messages are prose and were just shortened; a UI that greps them
             for "not mounted" breaks the next time they are edited. A closed set
             of codes is the stable contract.
        What: GET /v1/output/status on an absent volume.
        Test: reason is one of the declared OutputDirReason values.
        """
        from xgen.output_guard import OutputDirReason

        config, _ghost = self._unmounted_config(tmp_path, monkeypatch)
        client = TestClient(create_app(config))
        reason = client.get("/v1/output/status").json()["reason"]
        assert reason in {str(r) for r in OutputDirReason}

    def test_status_agrees_with_the_job_time_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The proactive answer is the guard's own answer, not a second opinion.

        Why: Two independent reachability checks WILL diverge — the banner would
             say "fine" while submission failed, or vice versa, and the user would
             have no way to tell which was lying. Reusing
             ensure_output_dir_writable is what makes divergence impossible.
        What: Compare the endpoint's message to the guard's own exception text for
              the same path.
        Test: identical strings.
        """
        from xgen.output_guard import OutputDirError, ensure_output_dir_writable

        config, _ghost = self._unmounted_config(tmp_path, monkeypatch)
        client = TestClient(create_app(config))
        message = client.get("/v1/output/status").json()["message"]

        with pytest.raises(OutputDirError) as exc_info:
            ensure_output_dir_writable(config.get_output_dir("images"))
        assert message == str(exc_info.value)


class TestOutputStatusIsRegistered:
    """The route is a real /v1 route, not something the Lightbox mount answers."""

    def test_route_is_registered_under_v1(self, writable_config: AppConfig) -> None:
        """The path appears in the app's own route table.

        Why: The Lightbox is mounted at "/" and captures everything, so a route
             that was never registered still returns *something*. The /v1
             namespace seal turns that into an explicit 404 — this asserts the
             positive case so a missing router is caught here rather than as a
             silently dead banner.
        What: Inspect create_app()'s route paths.
        Test: '/v1/output/status' is present.
        """
        app = create_app(writable_config)
        paths = {getattr(route, "path", None) for route in app.routes}
        for route in app.routes:
            original = getattr(route, "original_router", None)
            if original is not None:
                paths |= {getattr(r, "path", None) for r in original.routes}
        assert "/v1/output/status" in paths
